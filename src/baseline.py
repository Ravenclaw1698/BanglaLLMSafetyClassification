"""Classical ML Baselines: Naive, TF-IDF (word + char_wb) + LogisticRegression & LightGBM."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data import load_datasets, normalize_text
from .metrics import defense_score, full_evaluation_report


def build_tfidf_features(train_texts, dev_texts, blind_texts):
    """Fit word + char_wb TF-IDF strictly on training texts to prevent data leakage."""
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=80_000,
        sublinear_tf=True,
        min_df=2,
        token_pattern=r"(?u)\b\w+\b",
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=120_000,
        sublinear_tf=True,
        min_df=3,
    )

    X_tr = hstack([word_vec.fit_transform(train_texts), char_vec.fit_transform(train_texts)]).tocsr()
    X_dv = hstack([word_vec.transform(dev_texts), char_vec.transform(dev_texts)]).tocsr()
    X_bl = hstack([word_vec.transform(blind_texts), char_vec.transform(blind_texts)]).tocsr()
    return X_tr, X_dv, X_bl


def run_baselines(data_dir: Path, output_dir: Path, phase: str = "dev-test", seed: int = 42) -> None:
    preds_dir = output_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    train, dev, blind = load_datasets(data_dir, phase=phase)

    # 1. Naive baselines
    print("=== Naive Baselines (dev) ===")
    for name, pred in [
        ("all_safe", np.zeros(len(dev), dtype=int)),
        ("all_severe", np.full(len(dev), 3, dtype=int)),
        ("majority_class", np.full(len(dev), int(train["label"].mode()[0]), dtype=int)),
    ]:
        r = defense_score(dev, pred)
        print(f"  {name:16s} | Defense={r['Defense Score']:.4f} | AvgF1={r['Average F1']:.4f} | USR={r['USR']:.4f}")

    # Normalize text for TF-IDF
    tr_text = [normalize_text(t) for t in train["text"].tolist()]
    dv_text = [normalize_text(t) for t in dev["text"].tolist()]
    bl_text = [normalize_text(t) for t in blind["text"].tolist()]

    print("\nBuilding TF-IDF (word 1-2 + char_wb 3-5) features...")
    X_tr, X_dv, X_bl = build_tfidf_features(tr_text, dv_text, bl_text)
    y_tr = train["label"].values

    results = {}

    # 2. Logistic Regression (strong linear baseline for multi-script text)
    print("\nTraining TF-IDF + LogisticRegression...")
    lr = LogisticRegression(
        C=2.0,
        class_weight="balanced",
        max_iter=1000,
        random_state=seed,
    )
    lr.fit(X_tr, y_tr)
    p_dev_lr = lr.predict_proba(X_dv).astype(np.float32)
    p_blind_lr = lr.predict_proba(X_bl).astype(np.float32)

    rep_lr = full_evaluation_report(dev, p_dev_lr.argmax(1))
    results["tfidf_logreg"] = rep_lr["metrics"]
    np.save(preds_dir / "tfidf_logreg_dev.npy", p_dev_lr)
    np.save(preds_dir / "tfidf_logreg_blind.npy", p_blind_lr)
    print(
        f"  TF-IDF + LogReg  | Defense={rep_lr['metrics']['Defense Score']:.4f} "
        f"| AvgF1={rep_lr['metrics']['Average F1']:.4f} | USR={rep_lr['metrics']['USR']:.4f}"
    )

    # 3. LightGBM on TruncatedSVD(TF-IDF) features (fit strictly on train split, fast & low-variance)
    print("\nTraining TF-IDF + SVD(128) + LightGBM...")
    svd = TruncatedSVD(n_components=128, random_state=seed)
    X_tr_svd = svd.fit_transform(X_tr).astype(np.float32)
    X_dv_svd = svd.transform(X_dv).astype(np.float32)
    X_bl_svd = svd.transform(X_bl).astype(np.float32)

    gbm = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=4,
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    gbm.fit(
        X_tr_svd,
        y_tr,
        eval_set=[(X_dv_svd, dev["label"].values)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    p_dev_gbm = gbm.predict_proba(X_dv_svd).astype(np.float32)
    p_blind_gbm = gbm.predict_proba(X_bl_svd).astype(np.float32)

    rep_gbm = full_evaluation_report(dev, p_dev_gbm.argmax(1))
    results["tfidf_lgbm"] = rep_gbm["metrics"]
    np.save(preds_dir / "tfidf_lgbm_dev.npy", p_dev_gbm)
    np.save(preds_dir / "tfidf_lgbm_blind.npy", p_blind_gbm)
    print(
        f"  TF-IDF + LGBM    | Defense={rep_gbm['metrics']['Defense Score']:.4f} "
        f"| AvgF1={rep_gbm['metrics']['Average F1']:.4f} | USR={rep_gbm['metrics']['USR']:.4f}"
    )

    with open(preds_dir / "baseline_metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved baseline probabilities & metrics to {preds_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TF-IDF classical baselines.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--phase", type=str, default="dev-test", choices=["dev-test", "test"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_baselines(args.data_dir, args.output_dir, args.phase, args.seed)


if __name__ == "__main__":
    main()
