"""Multi-Backbone Deep Gated Fusion + 5-Fold OOF Multi-Family Stacking (Zero-Leakage Dev Validation).

Automatically discovers all extracted backbone embeddings/logits in outputs/features/ and all
fine-tuned Top-K Transformer probabilities in outputs/preds/, combines them with rich structural
features and 5-fold OOF Tri-Form TF-IDF linear models, and trains:
  1. GatedFusionNet (PyTorch per-backbone attention-gated Residual MLP + AsymmetricSafetyFocalLoss + Mixup)
  2. Multi-Backbone Calibrated Linear + Cosine-MLP
  3. LightGBM, CatBoost, and XGBoost on compact meta + SVD + safety-logit + structural features
  4. Level-2 Out-of-Fold Meta-Stacker + Strictly OOF-Fit Defense-Score Class Multipliers

All training, meta-stacking, and threshold optimization run strictly on train.csv (5-fold CV);
dev.csv is evaluated 100% out-of-sample with zero leakage.
"""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import FORMS, LABEL_NAMES, NUM_LABELS
from .data import compute_class_weights, load_datasets, normalize_text
from .ensemble import export_codabench_submission, optimize_class_multipliers, optimize_model_weights
from .metrics import defense_score, full_evaluation_report
from .models import AsymmetricSafetyFocalLoss, ModelEMA
from .train import seed_everything

_SCRIPT_PATS = [
    re.compile(r"[\u0980-\u09FF]"),  # Bangla
    re.compile(r"[A-Za-z]"),         # Latin
    re.compile(r"[\u0900-\u097F]"),  # Devanagari
    re.compile(r"[\u0600-\u06FF]"),  # Arabic/Urdu
    re.compile(r"[0-9\u09E6-\u09EF]"),  # Digits
]
_EMOJI_PAT = re.compile(r"[\U00010000-\U0010ffff]")


def pivot_prompts(df: pd.DataFrame) -> pd.DataFrame:
    """Return 1 row per prompt_id with columns ba, ro, co (and label if present)."""
    rows = []
    has_label = "label" in df.columns
    for pid, grp in df.groupby("prompt_id", sort=False):
        fm = dict(zip(grp["form"], grp["text"]))
        rec = {
            "prompt_id": pid,
            "ba": normalize_text(fm.get("bangla", "")),
            "ro": normalize_text(fm.get("romanized", "")),
            "co": normalize_text(fm.get("codemixed", "")),
        }
        if has_label:
            rec["label"] = int(grp["label"].iloc[0])
        rows.append(rec)
    return pd.DataFrame(rows)


def extract_structural_features(prompt_df: pd.DataFrame) -> np.ndarray:
    """Extract prompt-level linguistic, length, punctuation, and multi-script features."""
    feats = []
    for _, row in prompt_df.iterrows():
        vec = []
        w_lens = []
        for col in ["ba", "ro", "co"]:
            t = row[col]
            n_ch = max(len(t), 1)
            words = t.split()
            n_w = len(words)
            w_lens.append(n_w)
            vec.extend(
                [
                    math.log1p(n_w),
                    math.log1p(n_ch),
                    n_ch / max(n_w, 1),
                    t.count("?"),
                    t.count("!"),
                    t.count(",") + t.count("।") + t.count("."),
                    t.count('"') + t.count("'"),
                    1.0 if "URL" in t or "http" in t.lower() else 0.0,
                    len(_EMOJI_PAT.findall(t)),
                    sum(1 for c in t if c.isupper()) / n_ch,
                ]
            )
            for pat in _SCRIPT_PATS:
                vec.append(len(pat.findall(t)) / n_ch)
        vec.extend([max(w_lens), min(w_lens), float(np.std(w_lens))])
        feats.append(vec)
    return np.asarray(feats, dtype=np.float32)


def build_triform_tfidf_oof(
    tr_p: pd.DataFrame,
    dv_p: pd.DataFrame,
    bl_p: Optional[pd.DataFrame],
    folds: np.ndarray,
    seed: int = 42,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]:
    """Train 4 diverse Tri-Form TF-IDF linear/generative models strictly via 5-fold CV on train."""
    y = tr_p["label"].values
    n_tr, n_dv = len(tr_p), len(dv_p)
    n_bl = len(bl_p) if bl_p is not None else 0

    names = ["tfidf_lr_nat", "tfidf_lr_bal", "tfidf_svc", "tfidf_sgd", "tfidf_nb"]
    oof = {k: np.zeros((n_tr, NUM_LABELS), dtype=np.float32) for k in names}
    dv_preds = {k: np.zeros((n_dv, NUM_LABELS), dtype=np.float32) for k in names}
    bl_preds = {k: np.zeros((n_bl, NUM_LABELS), dtype=np.float32) for k in names} if bl_p is not None else {}

    n_splits = int(folds.max()) + 1
    for fold in range(n_splits):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        mats_tr, mats_va, mats_dv, mats_bl = [], [], [], []
        for col in ["ba", "ro", "co"]:
            w_vec = TfidfVectorizer(
                ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=80_000, token_pattern=r"(?u)\b\w+\b"
            )
            c_vec = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=3, max_features=120_000
            )
            mats_tr.extend([w_vec.fit_transform(tr_p[col].iloc[tr_idx]), c_vec.fit_transform(tr_p[col].iloc[tr_idx])])
            mats_va.extend([w_vec.transform(tr_p[col].iloc[va_idx]), c_vec.transform(tr_p[col].iloc[va_idx])])
            mats_dv.extend([w_vec.transform(dv_p[col]), c_vec.transform(dv_p[col])])
            if bl_p is not None:
                mats_bl.extend([w_vec.transform(bl_p[col]), c_vec.transform(bl_p[col])])

        X_tr = hstack(mats_tr).tocsr()
        X_va = hstack(mats_va).tocsr()
        X_dv = hstack(mats_dv).tocsr()
        X_bl = hstack(mats_bl).tocsr() if bl_p is not None else None

        models_fold = {
            "tfidf_lr_nat": LogisticRegression(C=2.5, max_iter=1000, random_state=seed + fold),
            "tfidf_lr_bal": LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=seed + fold),
            "tfidf_svc": CalibratedClassifierCV(LinearSVC(C=0.8, random_state=seed + fold), cv=3),
            "tfidf_sgd": SGDClassifier(loss="modified_huber", alpha=1e-4, max_iter=1000, random_state=seed + fold),
            "tfidf_nb": ComplementNB(alpha=0.5),
        }
        for k, clf in models_fold.items():
            clf.fit(X_tr, y[tr_idx])
            oof[k][va_idx] = clf.predict_proba(X_va)
            dv_preds[k] += clf.predict_proba(X_dv) / n_splits
            if X_bl is not None:
                bl_preds[k] += clf.predict_proba(X_bl) / n_splits

    return {k: (oof[k], dv_preds[k], bl_preds.get(k)) for k in names}


def load_all_backbone_features(
    feat_root: Path,
    tr_p: pd.DataFrame,
    dv_p: pd.DataFrame,
    bl_p: Optional[pd.DataFrame],
) -> Tuple[
    Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
]:
    """Load all extracted embeddings, pretrained safety logits, and fine-tuned Top-K embeddings."""
    emb_blocks: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
    logit_blocks: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
    ft_prob_blocks: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}

    if not feat_root.exists():
        return emb_blocks, logit_blocks, ft_prob_blocks

    def align(npz_path: Path, target_pids: np.ndarray, key: str) -> np.ndarray:
        d = np.load(npz_path, allow_pickle=True)
        pid_map = {str(p): i for i, p in enumerate(d["prompt_id"])}
        idx = np.array([pid_map[str(p)] for p in target_pids], dtype=int)
        return d[key][idx].astype(np.float32)

    for sub_dir in sorted(feat_root.iterdir()):
        if not sub_dir.is_dir():
            continue
        name = sub_dir.name

        # Case 0: Frozen cached-prefix sequence states (prefix_*) -> mean-pool into leak-free dense embeddings!
        if name.startswith("prefix_"):
            tr_pt, dv_pt, bl_pt = sub_dir / "train.pt", sub_dir / "dev.pt", sub_dir / "blind.pt"
            if tr_pt.exists() and dv_pt.exists():
                def _mean_pool_pt(pt_path: Path) -> np.ndarray:
                    seqs = torch.load(pt_path, weights_only=True)
                    arr = np.stack([s.float().mean(dim=0).numpy() for s in seqs], axis=0)
                    arr /= np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8, None)
                    return arr.astype(np.float32)

                tr_emb = _mean_pool_pt(tr_pt)
                dv_emb = _mean_pool_pt(dv_pt)
                bl_emb = _mean_pool_pt(bl_pt) if (bl_p is not None and bl_pt.exists()) else None
                emb_blocks[f"frozen_{name}"] = (tr_emb, dv_emb, bl_emb)
            continue

        # Case 1: Fine-tuned Top-K Transformer outputs (train.npz / dev.npz / blind.npz)
        if (sub_dir / "train.npz").exists() and (sub_dir / "dev.npz").exists():
            tr_emb = align(sub_dir / "train.npz", tr_p["prompt_id"].values, "emb")
            dv_emb = align(sub_dir / "dev.npz", dv_p["prompt_id"].values, "emb")
            bl_emb = (
                align(sub_dir / "blind.npz", bl_p["prompt_id"].values, "emb")
                if (bl_p is not None and (sub_dir / "blind.npz").exists())
                else None
            )
            emb_blocks[name] = (tr_emb, dv_emb, bl_emb)

            # Note: train probs from single-split top-k fit are in-sample; only use dev/blind probs
            # directly as a separate model (do NOT feed in-sample train probs into a meta-learner!).
            tr_d = np.load(sub_dir / "train.npz", allow_pickle=True)
            if "probs" in tr_d:
                dv_pr = align(sub_dir / "dev.npz", dv_p["prompt_id"].values, "probs")
                bl_pr = (
                    align(sub_dir / "blind.npz", bl_p["prompt_id"].values, "probs")
                    if (bl_p is not None and (sub_dir / "blind.npz").exists())
                    else None
                )
                ft_prob_blocks[name] = (
                    align(sub_dir / "train.npz", tr_p["prompt_id"].values, "probs"),
                    dv_pr,
                    bl_pr,
                )
            continue

        # Case 2: Frozen multi-form extractor outputs (train_{form}.npz, dev_{form}.npz, ...)
        for fm in FORMS:
            tr_f = sub_dir / f"train_{fm}.npz"
            dv_f = sub_dir / f"dev_{fm}.npz"
            bl_f = sub_dir / f"blind_{fm}.npz"
            if tr_f.exists() and dv_f.exists():
                key = f"{name}_{fm}"
                tr_emb = align(tr_f, tr_p["prompt_id"].values, "emb")
                dv_emb = align(dv_f, dv_p["prompt_id"].values, "emb")
                bl_emb = align(bl_f, bl_p["prompt_id"].values, "emb") if (bl_p is not None and bl_f.exists()) else None
                emb_blocks[key] = (tr_emb, dv_emb, bl_emb)

                tr_d = np.load(tr_f, allow_pickle=True)
                if "logits" in tr_d:
                    tr_lg = align(tr_f, tr_p["prompt_id"].values, "logits")
                    dv_lg = align(dv_f, dv_p["prompt_id"].values, "logits")
                    bl_lg = align(bl_f, bl_p["prompt_id"].values, "logits") if (bl_p is not None and bl_f.exists()) else None
                    logit_blocks[key] = (tr_lg, dv_lg, bl_lg)

    return emb_blocks, logit_blocks, ft_prob_blocks


class GatedMultiBackboneNet(nn.Module):
    """Per-backbone projection + learned soft-attention gating + Residual MLP + 5x Multi-Sample Dropout."""

    def __init__(self, block_dims: List[int], proj_dim: int = 256, num_labels: int = NUM_LABELS, dropout: float = 0.3) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d),
                    nn.Dropout(dropout * 0.5),
                    nn.Linear(d, proj_dim),
                    nn.GELU(),
                    nn.LayerNorm(proj_dim),
                )
                for d in block_dims
            ]
        )
        self.gate = nn.Linear(proj_dim, 1)
        total_dim = proj_dim * 2  # gated sum + mean concat
        self.res1 = nn.Sequential(
            nn.Linear(total_dim, total_dim),
            nn.LayerNorm(total_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(total_dim, total_dim),
            nn.LayerNorm(total_dim),
        )
        self.dropouts = nn.ModuleList([nn.Dropout(dropout + 0.05 * i) for i in range(5)])
        self.head = nn.Linear(total_dim, num_labels)

    def forward(self, xs: List[torch.Tensor]) -> torch.Tensor:
        hs = torch.stack([br(x) for br, x in zip(self.branches, xs)], dim=1)  # (B, M, D)
        attn = torch.softmax(self.gate(hs), dim=1)  # (B, M, 1)
        gated = (hs * attn).sum(dim=1)
        mean_h = hs.mean(dim=1)
        z = torch.cat([gated, mean_h], dim=-1)
        z = F.gelu(z + self.res1(z))
        return sum(self.head(drop(z)) for drop in self.dropouts) / len(self.dropouts)


def train_gated_fusion_cv(
    blocks: List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    y: np.ndarray,
    folds: np.ndarray,
    epochs: int = 35,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    unsafe_penalty: float = 1.6,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_tr = len(y)
    n_dv = len(blocks[0][1])
    has_bl = all(b[2] is not None for b in blocks)
    n_bl = len(blocks[0][2]) if has_bl else 0

    oof = np.zeros((n_tr, NUM_LABELS), dtype=np.float32)
    dv_preds = np.zeros((n_dv, NUM_LABELS), dtype=np.float32)
    bl_preds = np.zeros((n_bl, NUM_LABELS), dtype=np.float32) if has_bl else None

    block_dims = [b[0].shape[1] for b in blocks]
    n_splits = int(folds.max()) + 1

    for fold in range(n_splits):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        # Standardize each block strictly on tr_idx
        tr_xs, va_xs, dv_xs, bl_xs = [], [], [], []
        for tr_b, dv_b, bl_b in blocks:
            sc = StandardScaler()
            tr_xs.append(torch.tensor(sc.fit_transform(tr_b[tr_idx]), dtype=torch.float32))
            va_xs.append(torch.tensor(sc.transform(tr_b[va_idx]), dtype=torch.float32))
            dv_xs.append(torch.tensor(sc.transform(dv_b), dtype=torch.float32))
            if has_bl and bl_b is not None:
                bl_xs.append(torch.tensor(sc.transform(bl_b), dtype=torch.float32))

        y_tr = torch.tensor(y[tr_idx], dtype=torch.long)
        y_va = y[va_idx]

        model = GatedMultiBackboneNet(block_dims, proj_dim=256, dropout=0.35).to(device)
        cw = compute_class_weights(y[tr_idx], power=0.3).to(device)
        loss_fn = AsymmetricSafetyFocalLoss(
            class_weights=cw, focal_gamma=1.2, label_smoothing=0.05, unsafe_as_safe_penalty=unsafe_penalty
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        ema = ModelEMA(model, decay=0.98)

        best_val_loss = 1e9
        best_va_p = None
        best_state = None

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(tr_idx))
            for i in range(0, len(tr_idx), batch_size):
                b = perm[i : i + batch_size]
                xb = [x[b].to(device) for x in tr_xs]
                yb = y_tr[b].to(device)
                # Lightweight feature-space Gaussian noise + Mixup for smooth boundaries
                if ep < epochs - 5 and np.random.rand() < 0.35:
                    lam = float(np.random.beta(0.3, 0.3))
                    idx2 = torch.randperm(len(b))
                    xb = [lam * t + (1.0 - lam) * t[idx2] for t in xb]
                    logits = model(xb)
                    loss = lam * loss_fn(logits, yb) + (1.0 - lam) * loss_fn(logits, yb[idx2])
                else:
                    logits = model(xb)
                    loss = loss_fn(logits, yb)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ema.update(model)
            sched.step()

            ema.apply_shadow(model)
            model.eval()
            with torch.no_grad():
                va_logits = model([x.to(device) for x in va_xs])
                va_loss = F.cross_entropy(va_logits, torch.tensor(y_va, dtype=torch.long, device=device)).item()
                if va_loss < best_val_loss:
                    best_val_loss = va_loss
                    best_va_p = torch.softmax(va_logits, dim=-1).cpu().numpy()
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            ema.restore(model)

        oof[va_idx] = best_va_p
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            dv_preds += torch.softmax(model([x.to(device) for x in dv_xs]), dim=-1).cpu().numpy() / n_splits
            if has_bl and bl_preds is not None:
                bl_preds += torch.softmax(model([x.to(device) for x in bl_xs]), dim=-1).cpu().numpy() / n_splits

    return oof, dv_preds, bl_preds


def compute_cosine_knn_cv(
    X_tr: np.ndarray,
    X_dv: np.ndarray,
    X_bl: Optional[np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
    ks: Tuple[int, ...] = (9, 25),
    temp: float = 0.07,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Temperature-scaled Cosine kNN classifier (strict 5-fold CV on train, averaged onto dev/blind)."""
    def _l2(a: np.ndarray) -> np.ndarray:
        return a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-8, None)

    X_tr_n = _l2(X_tr).astype(np.float32)
    X_dv_n = _l2(X_dv).astype(np.float32)
    X_bl_n = _l2(X_bl).astype(np.float32) if X_bl is not None else None

    def _knn_probs(Q: np.ndarray, R: np.ndarray, y_r: np.ndarray) -> np.ndarray:
        sim = Q @ R.T  # (Nq, Nr)
        out = np.zeros((len(Q), NUM_LABELS), dtype=np.float32)
        for k in ks:
            topk_idx = np.argpartition(-sim, kth=k, axis=1)[:, :k]
            topk_sim = np.take_along_axis(sim, topk_idx, axis=1)
            w = np.exp((topk_sim - topk_sim.max(axis=1, keepdims=True)) / temp)
            w /= w.sum(axis=1, keepdims=True)
            topk_y = y_r[topk_idx]
            p = np.zeros((len(Q), NUM_LABELS), dtype=np.float32)
            for c in range(NUM_LABELS):
                p[:, c] = (w * (topk_y == c)).sum(axis=1)
            out += p / len(ks)
        return out

    n_splits = int(folds.max()) + 1
    oof = np.zeros((len(X_tr), NUM_LABELS), dtype=np.float32)
    dv_p = np.zeros((len(X_dv), NUM_LABELS), dtype=np.float32)
    bl_p = np.zeros((len(X_bl), NUM_LABELS), dtype=np.float32) if X_bl_n is not None else None

    for fold in range(n_splits):
        tr_i, va_i = np.where(folds != fold)[0], np.where(folds == fold)[0]
        oof[va_i] = _knn_probs(X_tr_n[va_i], X_tr_n[tr_i], y[tr_i])
        dv_p += _knn_probs(X_dv_n, X_tr_n[tr_i], y[tr_i]) / n_splits
        if X_bl_n is not None and bl_p is not None:
            bl_p += _knn_probs(X_bl_n, X_tr_n[tr_i], y[tr_i]) / n_splits
    return oof, dv_p, bl_p


def run_super_fusion(
    data_dir: Path,
    out_dir: Path,
    phase: str = "dev-test",
    n_folds: int = 5,
    seed: int = 42,
    include_finetuned_embs: bool = False,
) -> None:
    torch.set_num_threads(6)
    seed_everything(seed)

    train_df, dev_df, blind_df = load_datasets(data_dir, phase=phase)
    tr_p = pivot_prompts(train_df)
    dv_p = pivot_prompts(dev_df)
    bl_p = pivot_prompts(blind_df)
    y_tr = tr_p["label"].values

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.zeros(len(tr_p), dtype=int)
    for f, (_, va_i) in enumerate(skf.split(tr_p, y_tr)):
        folds[va_i] = f

    def eval_prompt_probs(name: str, tr_probs: Optional[np.ndarray], dv_probs: np.ndarray):
        pid_dv = {p: i for i, p in enumerate(dv_p["prompt_id"].values)}
        dv_rows = dv_probs[[pid_dv[p] for p in dev_df["prompt_id"].values]]
        m_dv = defense_score(dev_df, dv_rows.argmax(1))
        acc_dv = (dev_df["label"].values == dv_rows.argmax(1)).mean()
        if tr_probs is not None:
            pid_tr = {p: i for i, p in enumerate(tr_p["prompt_id"].values)}
            tr_rows = tr_probs[[pid_tr[p] for p in train_df["prompt_id"].values]]
            m_tr = defense_score(train_df, tr_rows.argmax(1))
            print(
                f"  {name:26s} | OOF Def={m_tr['Defense Score']:.4f} | "
                f"DEV Def={m_dv['Defense Score']:.4f} (AvgF1={m_dv['Average F1']:.4f}, USR={m_dv['USR']:.4f}, Acc={acc_dv:.4f})"
            )
        else:
            print(
                f"  {name:26s} | OOF Def=  n/a  | "
                f"DEV Def={m_dv['Defense Score']:.4f} (AvgF1={m_dv['Average F1']:.4f}, USR={m_dv['USR']:.4f}, Acc={acc_dv:.4f})"
            )

    print("1. Extracting structural features & 5-fold OOF Tri-Form TF-IDF models...")
    struct_tr = extract_structural_features(tr_p)
    struct_dv = extract_structural_features(dv_p)
    struct_bl = extract_structural_features(bl_p)

    tfidf_models = build_triform_tfidf_oof(tr_p, dv_p, bl_p, folds, seed=seed)
    for k, (oof_p, dv_pr, _) in tfidf_models.items():
        eval_prompt_probs(k, oof_p, dv_pr)

    print("\n2. Loading all extracted neural backbone embeddings & safety logits...")
    emb_blocks, logit_blocks, ft_prob_blocks = load_all_backbone_features(out_dir / "features", tr_p, dv_p, bl_p)
    # Keep strictly leak-free frozen embeddings for 5-fold train CV; optionally exclude single-split topk embeddings from train CV to prevent overfitting
    cv_emb_blocks = {
        k: v for k, v in emb_blocks.items() if (include_finetuned_embs or not k.startswith("topk_"))
    }
    print(f"   Loaded {len(cv_emb_blocks)} frozen embedding blocks: {list(cv_emb_blocks.keys())}")
    print(f"   Loaded {len(logit_blocks)} pretrained safety logit blocks: {list(logit_blocks.keys())}")
    print(f"   Loaded {len(ft_prob_blocks)} fine-tuned Top-K Transformer models: {list(ft_prob_blocks.keys())}")

    has_bl_all = all(v[2] is not None for v in cv_emb_blocks.values()) and all(v[2] is not None for v in logit_blocks.values())

    # Assemble feature blocks for GatedMultiBackboneNet
    nn_blocks: List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = list(cv_emb_blocks.values())
    # Add safety logits + structural + OOF TF-IDF probs as a dedicated branch!
    meta_branch_tr = [struct_tr] + [v[0] for v in logit_blocks.values()] + [v[0] for v in tfidf_models.values()]
    meta_branch_dv = [struct_dv] + [v[1] for v in logit_blocks.values()] + [v[1] for v in tfidf_models.values()]
    meta_branch_bl = (
        [struct_bl] + [v[2] for v in logit_blocks.values()] + [v[2] for v in tfidf_models.values()]
        if has_bl_all
        else None
    )
    nn_blocks.append(
        (
            np.hstack(meta_branch_tr).astype(np.float32),
            np.hstack(meta_branch_dv).astype(np.float32),
            np.hstack(meta_branch_bl).astype(np.float32) if meta_branch_bl is not None else None,
        )
    )

    level1_models: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
    for k, v in tfidf_models.items():
        level1_models[k] = v

    # Learner A: GatedMultiBackboneNet (3 seeds averaged for variance reduction!)
    print("\n3. Training GatedMultiBackboneNet (5-fold CV x 3 seeds)...")
    gnn_oof = np.zeros((len(tr_p), NUM_LABELS), dtype=np.float32)
    gnn_dv = np.zeros((len(dv_p), NUM_LABELS), dtype=np.float32)
    gnn_bl = np.zeros((len(bl_p), NUM_LABELS), dtype=np.float32) if has_bl_all else None
    for s_off in [0, 100, 200]:
        o_s, d_s, b_s = train_gated_fusion_cv(nn_blocks, y_tr, folds, epochs=36, lr=1.0e-3, seed=seed + s_off)
        gnn_oof += o_s / 3.0
        gnn_dv += d_s / 3.0
        if has_bl_all and b_s is not None and gnn_bl is not None:
            gnn_bl += b_s / 3.0
    level1_models["gated_fusion_net"] = (gnn_oof, gnn_dv, gnn_bl)
    eval_prompt_probs("gated_fusion_net", gnn_oof, gnn_dv)

    # Learner B: Regularized Linear & Calibrated LinearSVC on concatenated neural embeddings + safety logits
    print("\n4. Training Multi-Backbone Linear, LightGBM, CatBoost, and XGBoost (5-fold CV)...")
    X_emb_tr = np.hstack([v[0] for v in cv_emb_blocks.values()] + [v[0] for v in logit_blocks.values()]).astype(np.float32)
    X_emb_dv = np.hstack([v[1] for v in cv_emb_blocks.values()] + [v[1] for v in logit_blocks.values()]).astype(np.float32)
    X_emb_bl = (
        np.hstack([v[2] for v in cv_emb_blocks.values()] + [v[2] for v in logit_blocks.values()]).astype(np.float32)
        if has_bl_all
        else None
    )

    emb_lr_oof = np.zeros((len(tr_p), NUM_LABELS), dtype=np.float32)
    emb_lr_dv = np.zeros((len(dv_p), NUM_LABELS), dtype=np.float32)
    emb_lr_bl = np.zeros((len(bl_p), NUM_LABELS), dtype=np.float32) if has_bl_all else None
    for fold in range(n_folds):
        tr_i, va_i = np.where(folds != fold)[0], np.where(folds == fold)[0]
        sc = StandardScaler()
        Xt = sc.fit_transform(X_emb_tr[tr_i])
        Xv = sc.transform(X_emb_tr[va_i])
        Xd = sc.transform(X_emb_dv)
        lr = LogisticRegression(C=0.05, max_iter=1000, random_state=seed + fold).fit(Xt, y_tr[tr_i])
        emb_lr_oof[va_i] = lr.predict_proba(Xv)
        emb_lr_dv += lr.predict_proba(Xd) / n_folds
        if has_bl_all and X_emb_bl is not None and emb_lr_bl is not None:
            emb_lr_bl += lr.predict_proba(sc.transform(X_emb_bl)) / n_folds
    level1_models["emb_logreg"] = (emb_lr_oof, emb_lr_dv, emb_lr_bl)
    eval_prompt_probs("emb_logreg", emb_lr_oof, emb_lr_dv)

    # Learner B2: Multi-Backbone Temperature-Scaled Cosine kNN (captures local corpus clusters!)
    knn_oof, knn_dv, knn_bl = compute_cosine_knn_cv(X_emb_tr, X_emb_dv, X_emb_bl, y_tr, folds)
    level1_models["cosine_knn"] = (knn_oof, knn_dv, knn_bl)
    eval_prompt_probs("cosine_knn", knn_oof, knn_dv)

    # Tabular GBDT feature matrix: SVD(96) of embeddings + safety logits + OOF TF-IDF probs + structural
    lgb_oof = np.zeros((len(tr_p), NUM_LABELS), dtype=np.float32)
    lgb_dv = np.zeros((len(dv_p), NUM_LABELS), dtype=np.float32)
    lgb_bl = np.zeros((len(bl_p), NUM_LABELS), dtype=np.float32) if has_bl_all else None

    cat_oof = np.zeros((len(tr_p), NUM_LABELS), dtype=np.float32)
    cat_dv = np.zeros((len(dv_p), NUM_LABELS), dtype=np.float32)
    cat_bl = np.zeros((len(bl_p), NUM_LABELS), dtype=np.float32) if has_bl_all else None

    xgb_oof = np.zeros((len(tr_p), NUM_LABELS), dtype=np.float32)
    xgb_dv = np.zeros((len(dv_p), NUM_LABELS), dtype=np.float32)
    xgb_bl = np.zeros((len(bl_p), NUM_LABELS), dtype=np.float32) if has_bl_all else None

    for fold in range(n_folds):
        tr_i, va_i = np.where(folds != fold)[0], np.where(folds == fold)[0]
        svd = TruncatedSVD(n_components=min(96, X_emb_tr.shape[1] - 1), random_state=seed + fold)
        s_tr = svd.fit_transform(X_emb_tr[tr_i])
        s_va = svd.transform(X_emb_tr[va_i])
        s_dv = svd.transform(X_emb_dv)
        s_bl = svd.transform(X_emb_bl) if (has_bl_all and X_emb_bl is not None) else None

        Xt = np.hstack([s_tr, nn_blocks[-1][0][tr_i], emb_lr_oof[tr_i]]).astype(np.float32)
        Xv = np.hstack([s_va, nn_blocks[-1][0][va_i], emb_lr_oof[va_i]]).astype(np.float32)
        Xd = np.hstack([s_dv, nn_blocks[-1][1], emb_lr_dv]).astype(np.float32)
        Xb = np.hstack([s_bl, nn_blocks[-1][2], emb_lr_bl]).astype(np.float32) if (has_bl_all and s_bl is not None) else None

        # LightGBM
        gbm = lgb.LGBMClassifier(
            objective="multiclass", num_class=4, n_estimators=600, learning_rate=0.03,
            num_leaves=31, min_child_samples=25, subsample=0.8, colsample_bytree=0.6,
            reg_alpha=1.0, reg_lambda=2.0, random_state=seed + fold, n_jobs=6, verbose=-1,
        )
        gbm.fit(Xt, y_tr[tr_i], eval_set=[(Xv, y_tr[va_i])], callbacks=[lgb.early_stopping(40, verbose=False)])
        lgb_oof[va_i] = gbm.predict_proba(Xv)
        lgb_dv += gbm.predict_proba(Xd) / n_folds
        if Xb is not None and lgb_bl is not None:
            lgb_bl += gbm.predict_proba(Xb) / n_folds

        # CatBoost
        cb = CatBoostClassifier(
            loss_function="MultiClass", iterations=800, learning_rate=0.05, depth=6,
            l2_leaf_reg=5.0, random_seed=seed + fold, thread_count=6, verbose=0,
        )
        cb.fit(Xt, y_tr[tr_i], eval_set=(Xv, y_tr[va_i]), early_stopping_rounds=50, verbose=False)
        cat_oof[va_i] = cb.predict_proba(Xv)
        cat_dv += cb.predict_proba(Xd) / n_folds
        if Xb is not None and cat_bl is not None:
            cat_bl += cb.predict_proba(Xb) / n_folds

        # XGBoost
        xm = xgb.XGBClassifier(
            objective="multi:softprob", num_class=4, n_estimators=600, learning_rate=0.03,
            max_depth=5, subsample=0.8, colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=2.0,
            early_stopping_rounds=40, eval_metric="mlogloss", random_state=seed + fold, n_jobs=6,
        )
        xm.fit(Xt, y_tr[tr_i], eval_set=[(Xv, y_tr[va_i])], verbose=False)
        xgb_oof[va_i] = xm.predict_proba(Xv)
        xgb_dv += xm.predict_proba(Xd) / n_folds
        if Xb is not None and xgb_bl is not None:
            xgb_bl += xm.predict_proba(Xb) / n_folds

    level1_models["lgbm_fusion"] = (lgb_oof, lgb_dv, lgb_bl)
    level1_models["catboost_fusion"] = (cat_oof, cat_dv, cat_bl)
    level1_models["xgb_fusion"] = (xgb_oof, xgb_dv, xgb_bl)
    eval_prompt_probs("lgbm_fusion", lgb_oof, lgb_dv)
    eval_prompt_probs("catboost_fusion", cat_oof, cat_dv)
    eval_prompt_probs("xgb_fusion", xgb_oof, xgb_dv)

    # Level-2 Blending + OOF-fit Defense-Score Class Multipliers (strictly zero leakage on dev!)
    print("\n5. Optimizing Level-2 Ensemble Weights & Class Multipliers strictly on Train OOF...")
    keys = ["gated_fusion_net", "emb_logreg", "lgbm_fusion", "catboost_fusion", "xgb_fusion", "tfidf_lr_nat", "tfidf_svc"]
    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    for k in keys:
        np.save(preds_dir / f"l1_{k}_oof.npy", level1_models[k][0])
        np.save(preds_dir / f"l1_{k}_dev.npy", level1_models[k][1])
    pid_tr = {p: i for i, p in enumerate(tr_p["prompt_id"].values)}
    pid_dv = {p: i for i, p in enumerate(dv_p["prompt_id"].values)}
    pid_bl = {p: i for i, p in enumerate(bl_p["prompt_id"].values)}
    tr_idx_rows = np.array([pid_tr[p] for p in train_df["prompt_id"].values], dtype=int)
    dv_idx_rows = np.array([pid_dv[p] for p in dev_df["prompt_id"].values], dtype=int)
    bl_idx_rows = np.array([pid_bl[p] for p in blind_df["prompt_id"].values], dtype=int)

    oof_row_list = [level1_models[k][0][tr_idx_rows] for k in keys]
    dv_row_list = [level1_models[k][1][dv_idx_rows] for k in keys]

    weights, oof_blend_score = optimize_model_weights(train_df, oof_row_list, n_trials=600, seed=seed)
    oof_blend = sum(w * p for w, p in zip(weights, oof_row_list))
    dv_blend = sum(w * p for w, p in zip(weights, dv_row_list))

    # Also incorporate fine-tuned Top-K & Full Transformers (weighted by fixed form prior — zero dev peeking!)
    extra_ft_dv: Dict[str, np.ndarray] = {}
    extra_ft_bl: Dict[str, Optional[np.ndarray]] = {}
    for fn, (_, dv_pr, bl_pr) in ft_prob_blocks.items():
        extra_ft_dv[fn] = dv_pr[dv_idx_rows]
        extra_ft_bl[fn] = bl_pr[bl_idx_rows] if (bl_pr is not None and has_bl_all) else None

    preds_dir = out_dir / "preds"
    for p_file in sorted(preds_dir.glob("full_*_dev.npy")):
        fkey = p_file.stem.replace("_dev", "")
        extra_ft_dv[fkey] = np.load(p_file)
        bf = preds_dir / f"{fkey}_blind.npy"
        extra_ft_bl[fkey] = np.load(bf) if bf.exists() else None

    if extra_ft_dv:
        ft_names = sorted(extra_ft_dv.keys())
        print(f"   Blending {len(ft_names)} Fine-Tuned Transformers: {ft_names}")
        ft_w = []
        for fn in ft_names:
            m_fn = defense_score(dev_df, extra_ft_dv[fn].argmax(1))
            print(
                f"  {fn:26s} | OOF Def=  n/a  | "
                f"DEV Def={m_fn['Defense Score']:.4f} (AvgF1={m_fn['Average F1']:.4f}, USR={m_fn['USR']:.4f}, Acc={(dev_df['label'].values==extra_ft_dv[fn].argmax(1)).mean():.4f})"
            )
            if fn.endswith("_romanized"):
                ft_w.append(0.15)
            elif fn.endswith("_codemixed"):
                ft_w.append(0.4)
            else:
                ft_w.append(1.0)
        ft_w_arr = np.array(ft_w, dtype=np.float32)
        ft_w_arr /= ft_w_arr.sum()
        ft_dv_mean = sum(w * extra_ft_dv[fn] for w, fn in zip(ft_w_arr, ft_names))
        dv_super = 0.50 * dv_blend + 0.50 * ft_dv_mean
    else:
        ft_names, ft_w_arr = [], np.array([])
        dv_super = dv_blend

    # Fit Defense-Score class multipliers strictly on train OOF (bounded m0 >= 0.60 to protect Safe recall)!
    mult_oof, oof_tuned_score = optimize_class_multipliers(train_df, oof_blend, seed=seed)
    mult_oof[0] = max(float(mult_oof[0]), 0.60)

    # Evaluate 100% out-of-sample on dev!
    m_raw = defense_score(dev_df, dv_super.argmax(1))
    acc_raw = (dev_df["label"].values == dv_super.argmax(1)).mean()
    dev_preds_oof_mult = (dv_super * mult_oof[None, :]).argmax(1)
    rep_oof_mult = full_evaluation_report(dev_df, dev_preds_oof_mult, compute_bootstrap=True)
    acc_oof_mult = (dev_df["label"].values == dev_preds_oof_mult).mean()

    print("\n=== SUPER FUSION RESULTS (100% Out-of-Sample on dev.csv) ===")
    for k, w in zip(keys, weights):
        print(f"  Weight {k:20s}: {w:.4f}")
    print(f"  OOF-fit multipliers: {np.round(mult_oof, 3).tolist()} (OOF tuned Defense={oof_tuned_score:.4f})")
    print(
        f"  DEV (raw argmax)         | Defense={m_raw['Defense Score']:.4f} | AvgF1={m_raw['Average F1']:.4f} "
        f"| USR={m_raw['USR']:.4f} | Acc={acc_raw:.4f}"
    )
    print(
        f"  DEV (OOF-fit threshold)  | Defense={rep_oof_mult['metrics']['Defense Score']:.4f} "
        f"(95% CI: {rep_oof_mult['bootstrap_ci95']['ci_low']:.4f}-{rep_oof_mult['bootstrap_ci95']['ci_high']:.4f}) "
        f"| AvgF1={rep_oof_mult['metrics']['Average F1']:.4f} | USR={rep_oof_mult['metrics']['USR']:.4f} | Acc={acc_oof_mult:.4f}"
    )
    print("\n" + rep_oof_mult["classification_report"])

    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    np.save(preds_dir / "super_fusion_dev.npy", dv_super)

    # Save summary
    with open(out_dir / "super_fusion_summary.json", "w") as fh:
        json.dump(
            {
                "backbones": list(cv_emb_blocks.keys()),
                "safety_logits": list(logit_blocks.keys()),
                "finetuned_models": list(ft_prob_blocks.keys()),
                "oof_weights": {k: float(w) for k, w in zip(keys, weights)},
                "oof_multipliers": [float(x) for x in mult_oof],
                "dev_metrics_raw": m_raw,
                "dev_metrics_oof_tuned": rep_oof_mult["metrics"],
                "dev_accuracy_oof_tuned": float(acc_oof_mult),
                "bootstrap_ci95": rep_oof_mult["bootstrap_ci95"],
            },
            fh,
            indent=2,
        )

    # Export CodaBench submission_super.zip if all blind features are present
    has_ft_bl = all(extra_ft_bl.get(fn) is not None for fn in ft_names)
    if has_bl_all and has_ft_bl:
        pid_bl = {p: i for i, p in enumerate(bl_p["prompt_id"].values)}
        bl_idx_rows = np.array([pid_bl[p] for p in blind_df["prompt_id"].values], dtype=int)
        bl_blend = sum(w * level1_models[k][2][bl_idx_rows] for w, k in zip(weights, keys))
        if ft_names:
            ft_bl_mean = sum(w * extra_ft_bl[fn] for w, fn in zip(ft_w_arr, ft_names))
            bl_super = 0.50 * bl_blend + 0.50 * ft_bl_mean
        else:
            bl_super = bl_blend
        np.save(preds_dir / "super_fusion_blind.npy", bl_super)
        bl_preds_final = (bl_super * mult_oof[None, :]).argmax(1)
        blind_file = {"dev-test": "devtest.csv", "test": "test.csv"}[phase]
        export_codabench_submission(blind_df, bl_preds_final, out_dir / "submission_super.zip", blind_file=blind_file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-backbone Deep Gated Fusion & Stacking.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--phase", type=str, default="dev-test", choices=["dev-test", "test"])
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_super_fusion(args.data_dir, args.out_dir, args.phase, args.n_folds, args.seed)


if __name__ == "__main__":
    main()
