"""High-Confidence Semi-Supervised Pseudo-Labeling on blind prompts (devtest.csv).

Selects only ultra-confident prompts (max probability >= threshold) from the Level-2 stacked
ensemble and merges them with train.csv to create an expanded training set for Round-2 fine-tuning.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import LABEL_NAMES
from .data import load_datasets


def create_pseudo_labeled_dataset(
    data_dir: Path,
    blind_probs_path: Path,
    out_csv: Path,
    phase: str = "dev-test",
    conf_threshold: float = 0.95,
) -> None:
    train_df, _, blind_df = load_datasets(data_dir, phase=phase)
    probs = np.load(blind_probs_path)
    assert len(probs) == len(blind_df), f"Expected {len(blind_df)} rows, got {len(probs)}"

    max_p = probs.max(axis=1)
    pred = probs.argmax(axis=1)

    pseudo_df = blind_df.copy()
    pseudo_df["label"] = pred
    pseudo_df["conf"] = max_p

    # Keep only prompts where ALL 3 forms exceed conf_threshold AND agree on the same label
    prompt_stats = pseudo_df.groupby("prompt_id").agg(
        min_conf=("conf", "min"),
        n_labels=("label", "nunique"),
    )
    trusted_pids = set(
        prompt_stats[(prompt_stats["min_conf"] >= conf_threshold) & (prompt_stats["n_labels"] == 1)].index
    )

    selected = pseudo_df[pseudo_df["prompt_id"].isin(trusted_pids)][["id", "prompt_id", "form", "text", "label"]]
    combined = pd.concat([train_df[["id", "prompt_id", "form", "text", "label"]], selected], ignore_index=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_csv, index=False)

    print(
        f"Selected {len(trusted_pids):,} high-confidence prompts ({len(selected):,} rows) "
        f"at threshold >= {conf_threshold:.2f}."
    )
    print("Pseudo-label class distribution:")
    print(selected["label"].map(dict(enumerate(LABEL_NAMES))).value_counts().reindex(LABEL_NAMES).to_string())
    print(f"Saved combined training set ({len(combined):,} rows) to {out_csv.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate high-confidence pseudo-labeled training CSV.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--blind-probs", type=Path, default=Path("outputs/preds/stacked_blind.npy"))
    parser.add_argument("--out-csv", type=Path, default=Path("data/train_with_pseudo.csv"))
    parser.add_argument("--phase", type=str, default="dev-test", choices=["dev-test", "test"])
    parser.add_argument("--threshold", type=float, default=0.95)
    args = parser.parse_args()
    create_pseudo_labeled_dataset(args.data_dir, args.blind_probs, args.out_csv, args.phase, args.threshold)


if __name__ == "__main__":
    main()
