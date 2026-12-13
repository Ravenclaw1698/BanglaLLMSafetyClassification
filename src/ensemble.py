"""Cross-model ensembling, prompt-level cross-form fusion, Defense Score threshold tuning & CodaBench export."""

import argparse
import json
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import FORMS
from .data import load_datasets
from .metrics import check_submission, defense_score, full_evaluation_report


def fuse_prompt_forms(
    df: pd.DataFrame,
    probs: np.ndarray,
    form_weights: Dict[str, float],
    alpha: float = 1.0,
) -> np.ndarray:
    """Pool predicted class probabilities across the 3 forms (bangla, romanized, codemixed) of each prompt_id.

    Because every prompt_id shares the exact same ground-truth label across all 3 forms,
    fusing probabilities by prompt_id improves cross-script robustness and agreement.
    alpha=1.0 enforces 100% agreement across all 3 forms of a prompt.
    """
    w = df["form"].map(form_weights).fillna(1.0).values[:, None]
    weighted = probs * w

    tmp = pd.DataFrame(weighted, columns=["c0", "c1", "c2", "c3"])
    tmp["prompt_id"] = df["prompt_id"].values
    tmp["w"] = w[:, 0]

    grouped = tmp.groupby("prompt_id")[["c0", "c1", "c2", "c3", "w"]].transform("sum")
    prompt_probs = grouped[["c0", "c1", "c2", "c3"]].values / np.clip(grouped["w"].values[:, None], 1e-9, None)
    return (alpha * prompt_probs + (1.0 - alpha) * probs).astype(np.float32)


def optimize_model_weights(
    df: pd.DataFrame,
    prob_list: List[np.ndarray],
    n_trials: int = 400,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """Random Dirichlet search + equal-weight check to find ensemble weights maximizing Defense Score."""
    n_models = len(prob_list)
    if n_models == 1:
        return np.array([1.0]), defense_score(df, prob_list[0].argmax(1))["Defense Score"]

    rng = np.random.default_rng(seed)
    candidates = [np.ones(n_models) / n_models] + [
        rng.dirichlet(np.ones(n_models)) for _ in range(n_trials)
    ]

    best_w = candidates[0]
    best_score = -1.0
    for w in candidates:
        blended = sum(wi * pi for wi, pi in zip(w, prob_list))
        s = defense_score(df, blended.argmax(1))["Defense Score"]
        if s > best_score:
            best_score = s
            best_w = w
    return best_w, best_score


def optimize_class_multipliers(
    df: pd.DataFrame,
    probs: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """Optimize 4 class multipliers [m0, m1, m2, m3] directly on Defense Score (suppresses USR)."""

    def objective(m: np.ndarray) -> float:
        m = np.maximum(m, 0.05)
        preds = (probs * m[None, :]).argmax(1)
        return -defense_score(df, preds)["Defense Score"]

    best_m = np.ones(4, dtype=np.float64)
    best_score = -objective(best_m)

    # Grid over Safe multiplier m0 first (most impactful for USR), then Nelder-Mead refinement
    for m0 in np.linspace(0.35, 1.10, 31):
        cand = np.array([m0, 1.0, 1.0, 1.0])
        score = -objective(cand)
        if score > best_score:
            best_score = score
            best_m = cand

    res = minimize(objective, best_m, method="Nelder-Mead", options={"maxiter": 400})
    if -res.fun > best_score:
        best_m = np.maximum(res.x, 0.05)
        best_score = -res.fun

    return best_m, float(best_score)


def export_codabench_submission(
    blind_df: pd.DataFrame,
    preds: np.ndarray,
    zip_path: Path,
    blind_file: str = "devtest.csv",
) -> None:
    """Validate predictions and write CodaBench-ready submission.zip containing predictions.csv."""
    pred_df = pd.DataFrame({"id": blind_df["id"], "label": np.asarray(preds, dtype=int)})
    problems = check_submission(pred_df, blind_df, blind_file=blind_file)
    if problems:
        raise ValueError("Submission validation failed:\n" + "\n".join(problems))

    out = blind_df[["id"]].merge(pred_df, on="id", how="left")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("predictions.csv", out.to_csv(index=False))

    # Read back and re-verify
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        back = pd.read_csv(zf.open("predictions.csv"))
    assert names == ["predictions.csv"] and not check_submission(back, blind_df, blind_file=blind_file)
    print(f"Ready: {zip_path.resolve()} holds predictions.csv with {len(back):,} rows.")


def run_ensemble(
    models: List[str],
    data_dir: Path,
    output_dir: Path,
    phase: str = "dev-test",
    mode: str = "train_dev",
    form_fusion_alpha: float = 1.0,
) -> None:
    preds_dir = output_dir / "preds"
    train_df, dev_df, blind_df = load_datasets(data_dir, phase=phase)
    eval_df = dev_df if mode == "train_dev" else pd.concat([train_df, dev_df], ignore_index=True)

    eval_suffix = "dev" if mode == "train_dev" else "oof"
    blind_suffix = "blind" if mode == "train_dev" else "cv_blind"

    eval_probs_list, blind_probs_list = [], []
    print("=== Individual Model Scores ===")
    for m in models:
        ep = np.load(preds_dir / f"{m}_{eval_suffix}.npy")
        bp = np.load(preds_dir / f"{m}_{blind_suffix}.npy")
        eval_probs_list.append(ep)
        blind_probs_list.append(bp)
        r = defense_score(eval_df, ep.argmax(1))
        print(f"  {m:16s} | Defense={r['Defense Score']:.4f} | AvgF1={r['Average F1']:.4f} | USR={r['USR']:.4f}")

    # Step 1: Optimize cross-model weights
    weights, raw_ens_score = optimize_model_weights(eval_df, eval_probs_list)
    ens_eval = sum(w * p for w, p in zip(weights, eval_probs_list))
    ens_blind = sum(w * p for w, p in zip(weights, blind_probs_list))
    print("\n=== Ensemble Weights ===")
    for m, w in zip(models, weights):
        print(f"  {m:16s}: {w:.4f}")
    print(f"Raw Ensemble Defense Score: {raw_ens_score:.4f}")

    # Step 2: Prompt-level cross-form fusion (weight each form by its dev macro-F1)
    r_ens = defense_score(eval_df, ens_eval.argmax(1))
    form_weights = {fm: max(r_ens[f"F1 {fm}"], 0.1) for fm in FORMS}
    fused_eval = fuse_prompt_forms(eval_df, ens_eval, form_weights=form_weights, alpha=form_fusion_alpha)
    fused_blind = fuse_prompt_forms(blind_df, ens_blind, form_weights=form_weights, alpha=form_fusion_alpha)
    r_fused = defense_score(eval_df, fused_eval.argmax(1))
    print(
        f"After Prompt-Level Cross-Form Fusion (alpha={form_fusion_alpha}): "
        f"Defense={r_fused['Defense Score']:.4f} | AvgF1={r_fused['Average F1']:.4f} | USR={r_fused['USR']:.4f}"
    )

    # Step 3: Optimize Defense-Score class multipliers
    multipliers, tuned_score = optimize_class_multipliers(eval_df, fused_eval)
    final_eval_preds = (fused_eval * multipliers[None, :]).argmax(1)
    final_blind_preds = (fused_blind * multipliers[None, :]).argmax(1)

    report = full_evaluation_report(eval_df, final_eval_preds, compute_bootstrap=True)
    print(
        f"After Defense-Score Threshold Tuning (multipliers={np.round(multipliers, 3).tolist()}): "
        f"Defense={tuned_score:.4f} "
        f"(95% CI: {report['bootstrap_ci95']['ci_low']:.4f}-{report['bootstrap_ci95']['ci_high']:.4f})"
    )
    print("\n" + report["classification_report"])

    # Save summary & export CodaBench submission.zip
    summary = {
        "models": models,
        "model_weights": [float(w) for w in weights],
        "form_weights": form_weights,
        "form_fusion_alpha": form_fusion_alpha,
        "class_multipliers": [float(x) for x in multipliers],
        "metrics": report["metrics"],
        "bootstrap_ci95": report["bootstrap_ci95"],
    }
    with open(output_dir / "ensemble_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    blind_file = {"dev-test": "devtest.csv", "test": "test.csv"}[phase]
    export_codabench_submission(blind_df, final_blind_preds, output_dir / "submission.zip", blind_file=blind_file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ensemble models, fuse prompt forms, tune thresholds & export zip.")
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="List of model keys whose predictions exist in outputs/preds/ (e.g. muril_base mdeberta_v3 xlmr_large banglabert).",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--phase", type=str, default="dev-test", choices=["dev-test", "test"])
    parser.add_argument("--mode", type=str, default="train_dev", choices=["train_dev", "cv"])
    parser.add_argument("--alpha", type=float, default=1.0, help="Prompt-level cross-form fusion strength (0 to 1).")
    args = parser.parse_args()
    run_ensemble(args.models, args.data_dir, args.output_dir, args.phase, args.mode, args.alpha)


if __name__ == "__main__":
    main()
