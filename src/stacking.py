"""Level-2 Prompt-Level Meta-Stacking (LogisticRegression + LightGBM) + Nested Defense-Score Tuning.

Learns non-linear cross-model & cross-form interactions (e.g., trusting BanglaBERT on native Bangla,
MuRIL on Romanized, Qwen2.5-7B on long jailbreaks) using strictly out-of-fold meta-features.
"""

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .config import FORMS
from .data import load_datasets
from .ensemble import export_codabench_submission, optimize_class_multipliers
from .metrics import defense_score, full_evaluation_report


def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1.0)
    return -np.sum(p * np.log(p), axis=-1, keepdims=True)


def build_prompt_meta_features(
    df: pd.DataFrame,
    model_probs: List[np.ndarray],
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Aggregate per-form probabilities of all models into 1 rich feature vector per prompt_id."""
    prompt_ids = df["prompt_id"].drop_duplicates().values
    pid_to_idx = {pid: i for i, pid in enumerate(prompt_ids)}
    n_prompts = len(prompt_ids)

    blocks = []
    # Per-model, per-form probabilities + entropy
    for probs in model_probs:
        per_form = []
        for fm in FORMS:
            mat = np.zeros((n_prompts, 4), dtype=np.float32)
            mask = df["form"].values == fm
            idxs = np.array([pid_to_idx[p] for p in df["prompt_id"].values[mask]], dtype=int)
            mat[idxs] = probs[mask]
            per_form.append(mat)
            blocks.append(mat)
            blocks.append(_entropy(mat))
        # Cross-form mean & std for this model
        stacked_forms = np.stack(per_form, axis=0)  # (3, n_prompts, 4)
        blocks.append(stacked_forms.mean(axis=0))
        blocks.append(stacked_forms.std(axis=0))

    # Cross-model mean & std across all models (averaged over forms)
    all_model_means = np.stack(
        [
            np.mean(
                [
                    blocks[m_idx * (len(FORMS) * 2 + 2) + f_idx * 2]
                    for f_idx in range(len(FORMS))
                ],
                axis=0,
            )
            for m_idx in range(len(model_probs))
        ],
        axis=0,
    )
    blocks.append(all_model_means.mean(axis=0))
    blocks.append(all_model_means.std(axis=0))

    # Prompt length features per form (captures long jailbreak prompts)
    for fm in FORMS:
        lens = np.zeros((n_prompts, 2), dtype=np.float32)
        mask = df["form"].values == fm
        idxs = np.array([pid_to_idx[p] for p in df["prompt_id"].values[mask]], dtype=int)
        texts = df["text"].values[mask]
        lens[idxs, 0] = np.log1p([len(t.split()) for t in texts])
        lens[idxs, 1] = np.log1p([len(t) for t in texts])
        blocks.append(lens)

    X = np.hstack(blocks).astype(np.float32)
    meta_df = pd.DataFrame({"prompt_id": prompt_ids})
    if "label" in df.columns:
        label_map = df.drop_duplicates("prompt_id").set_index("prompt_id")["label"].to_dict()
        meta_df["label"] = [int(label_map[p]) for p in prompt_ids]
    return meta_df, X


def run_stacking(
    models: List[str],
    data_dir: Path,
    output_dir: Path,
    phase: str = "dev-test",
    mode: str = "train_dev",
    n_meta_folds: int = 5,
    seed: int = 42,
) -> None:
    preds_dir = output_dir / "preds"
    train_df, dev_df, blind_df = load_datasets(data_dir, phase=phase)
    eval_df = dev_df if mode == "train_dev" else pd.concat([train_df, dev_df], ignore_index=True)

    eval_suffix = "dev" if mode == "train_dev" else "oof"
    blind_suffix = "blind" if mode == "train_dev" else "cv_blind"

    eval_probs = [np.load(preds_dir / f"{m}_{eval_suffix}.npy") for m in models]
    blind_probs = [np.load(preds_dir / f"{m}_{blind_suffix}.npy") for m in models]

    meta_eval_df, X_eval = build_prompt_meta_features(eval_df, eval_probs)
    meta_blind_df, X_blind = build_prompt_meta_features(blind_df, blind_probs)
    y_eval = meta_eval_df["label"].values

    skf = StratifiedKFold(n_splits=n_meta_folds, shuffle=True, random_state=seed)
    oof_lr = np.zeros((len(meta_eval_df), 4), dtype=np.float32)
    oof_lgb = np.zeros((len(meta_eval_df), 4), dtype=np.float32)
    bl_lr = np.zeros((len(meta_blind_df), 4), dtype=np.float32)
    bl_lgb = np.zeros((len(meta_blind_df), 4), dtype=np.float32)

    for tr_idx, va_idx in skf.split(X_eval, y_eval):
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_eval[tr_idx])
        X_va_s = scaler.transform(X_eval[va_idx])
        X_bl_s = scaler.transform(X_blind)

        lr = LogisticRegression(C=0.5, max_iter=1000, random_state=seed)
        lr.fit(X_tr_s, y_eval[tr_idx])
        oof_lr[va_idx] = lr.predict_proba(X_va_s)
        bl_lr += lr.predict_proba(X_bl_s) / n_meta_folds

        gbm = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=4,
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=seed,
            verbose=-1,
        )
        gbm.fit(
            X_eval[tr_idx],
            y_eval[tr_idx],
            eval_set=[(X_eval[va_idx], y_eval[va_idx])],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        oof_lgb[va_idx] = gbm.predict_proba(X_eval[va_idx])
        bl_lgb += gbm.predict_proba(X_blind) / n_meta_folds

    # Blend linear + non-linear meta-learners
    oof_stack_prompt = 0.5 * oof_lr + 0.5 * oof_lgb
    bl_stack_prompt = 0.5 * bl_lr + 0.5 * bl_lgb

    # Expand back to row-level for exact Defense Score evaluation
    pid_to_eval = {p: i for i, p in enumerate(meta_eval_df["prompt_id"].values)}
    pid_to_bl = {p: i for i, p in enumerate(meta_blind_df["prompt_id"].values)}
    oof_stack_rows = oof_stack_prompt[[pid_to_eval[p] for p in eval_df["prompt_id"].values]]
    bl_stack_rows = bl_stack_prompt[[pid_to_bl[p] for p in blind_df["prompt_id"].values]]

    # Save stacked probabilities (also useful for pseudo-labeling)
    np.save(preds_dir / "stacked_eval.npy", oof_stack_rows)
    np.save(preds_dir / "stacked_blind.npy", bl_stack_rows)

    raw_metrics = defense_score(eval_df, oof_stack_rows.argmax(1))
    print(
        f"Level-2 Meta-Stacker (raw argmax) | Defense={raw_metrics['Defense Score']:.4f} "
        f"| AvgF1={raw_metrics['Average F1']:.4f} | USR={raw_metrics['USR']:.4f}"
    )

    multipliers, tuned_score = optimize_class_multipliers(eval_df, oof_stack_rows, seed=seed)
    final_eval_preds = (oof_stack_rows * multipliers[None, :]).argmax(1)
    final_blind_preds = (bl_stack_rows * multipliers[None, :]).argmax(1)

    report = full_evaluation_report(eval_df, final_eval_preds, compute_bootstrap=True)
    acc = float((eval_df["label"].values == final_eval_preds).mean())
    print(
        f"Level-2 Meta-Stacker (tuned)      | Defense={tuned_score:.4f} | Accuracy={acc:.4f} "
        f"| 95% CI=({report['bootstrap_ci95']['ci_low']:.4f}-{report['bootstrap_ci95']['ci_high']:.4f})"
    )
    print("\n" + report["classification_report"])

    with open(output_dir / "stacking_summary.json", "w") as fh:
        json.dump(
            {
                "models": models,
                "class_multipliers": [float(x) for x in multipliers],
                "accuracy": acc,
                "metrics": report["metrics"],
                "bootstrap_ci95": report["bootstrap_ci95"],
            },
            fh,
            indent=2,
        )

    blind_file = {"dev-test": "devtest.csv", "test": "test.csv"}[phase]
    export_codabench_submission(blind_df, final_blind_preds, output_dir / "submission_stacked.zip", blind_file=blind_file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Level-2 Prompt-Level Meta-Stacking for BanglaKnight.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--phase", type=str, default="dev-test", choices=["dev-test", "test"])
    parser.add_argument("--mode", type=str, default="train_dev", choices=["train_dev", "cv"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_stacking(args.models, args.data_dir, args.output_dir, args.phase, args.mode, seed=args.seed)


if __name__ == "__main__":
    main()
