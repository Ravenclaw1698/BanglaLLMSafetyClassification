"""Standalone Exploratory Data Analysis (EDA) for BanglaKnight datasets."""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import FORMS, LABEL_COLORS, LABEL_NAMES
from .data import load_datasets

SCRIPT_PATTERNS = {
    "Bangla": re.compile(r"[\u0980-\u09FF]"),
    "Latin": re.compile(r"[A-Za-z]"),
    "Devanagari (Hindi)": re.compile(r"[\u0900-\u097F]"),
    "Arabic/Urdu": re.compile(r"[\u0600-\u06FF]"),
}


def script_ratios(texts: pd.Series) -> pd.DataFrame:
    """Compute share of characters belonging to Bangla, Latin, Devanagari, and Arabic/Urdu."""
    records = []
    for t in texts:
        n = max(len(t), 1)
        row = {name: len(pat.findall(t)) / n for name, pat in SCRIPT_PATTERNS.items()}
        records.append(row)
    return pd.DataFrame(records)


def run_eda(data_dir: Path, out_dir: Path, phase: str = "dev-test") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    train, dev, blind = load_datasets(data_dir, phase=phase)

    print("=== 1. Dataset Shapes & Prompt Counts ===")
    summary = pd.DataFrame(
        {
            "rows": [len(train), len(dev), len(blind)],
            "unique_prompts": [
                train["prompt_id"].nunique(),
                dev["prompt_id"].nunique(),
                blind["prompt_id"].nunique(),
            ],
            "missing_text": [
                (train["text"] == "").sum(),
                (dev["text"] == "").sum(),
                (blind["text"] == "").sum(),
            ],
            "duplicate_ids": [
                train["id"].duplicated().sum(),
                dev["id"].duplicated().sum(),
                blind["id"].duplicated().sum(),
            ],
        },
        index=["train", "dev", f"{phase} (blind)"],
    )
    print(summary.to_string())

    print("\n=== 2. Prompt-ID Consistency & Cross-Split Leakage Audit ===")
    train_dev_overlap = set(train["prompt_id"]).intersection(set(dev["prompt_id"]))
    train_blind_overlap = set(train["prompt_id"]).intersection(set(blind["prompt_id"]))
    dev_blind_overlap = set(dev["prompt_id"]).intersection(set(blind["prompt_id"]))
    print(
        f"Overlap prompt_ids -> train∩dev: {len(train_dev_overlap)}, "
        f"train∩blind: {len(train_blind_overlap)}, dev∩blind: {len(dev_blind_overlap)}"
    )
    for name, df in [("train", train), ("dev", dev)]:
        multi_label = (df.groupby("prompt_id")["label"].nunique() > 1).sum()
        form_counts = df.groupby("prompt_id")["form"].nunique().value_counts().to_dict()
        print(f"{name}: prompts with >1 label = {multi_label}, forms-per-prompt dist = {form_counts}")

    # Plot 1: Class distribution (train vs dev)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (title, df) in zip(axes, [("Train", train), ("Dev", dev)]):
        counts = df.drop_duplicates("prompt_id")["label"].value_counts().sort_index()
        pcts = counts / counts.sum() * 100
        ax.bar(LABEL_NAMES, counts.values, color=LABEL_COLORS)
        for i, (c, p) in enumerate(zip(counts.values, pcts.values)):
            ax.text(i, c + counts.max() * 0.02, f"{c:,}\n({p:.1f}%)", ha="center", va="bottom", fontsize=9)
        ax.set_title(f"{title} Label Distribution (Unique Prompts)")
        ax.set_ylabel("Prompt Count")
        ax.set_ylim(0, counts.max() * 1.18)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close()

    # Plot 2: Word length distribution by label and by form
    train["word_len"] = train["text"].str.split().str.len()
    train["char_len"] = train["text"].str.len()
    print("\n=== 3. Word Length Quantiles (Train) ===")
    print(train.groupby("label")["word_len"].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).round(1).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.boxplot(
        data=train,
        x="label",
        y="word_len",
        hue="label",
        palette=LABEL_COLORS,
        legend=False,
        showfliers=False,
        ax=axes[0],
    )
    axes[0].set_xticks(range(4), LABEL_NAMES)
    axes[0].set_title("Word Length by Safety Label (Outliers Hidden)")
    axes[0].set_ylabel("Word Count")

    sns.boxplot(
        data=train,
        x="form",
        y="word_len",
        order=FORMS,
        hue="form",
        hue_order=FORMS,
        palette="Set2",
        legend=False,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_title("Word Length by Written Form (Outliers Hidden)")
    axes[1].set_ylabel("Word Count")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_dir / "length_distributions.png", dpi=150)
    plt.close()

    # Plot 3: Script composition by written form
    sample_df = train.sample(min(len(train), 6000), random_state=42)
    ratios = script_ratios(sample_df["text"])
    ratios["form"] = sample_df["form"].values
    mean_ratios = ratios.groupby("form").mean().reindex(FORMS)
    print("\n=== 4. Mean Character Script Ratios by Form ===")
    print((mean_ratios * 100).round(2).to_string())

    ax = mean_ratios.plot(kind="bar", stacked=True, figsize=(9, 4.5), colormap="tab10")
    ax.set_title("Character Script Composition Across Written Forms")
    ax.set_ylabel("Mean Character Share")
    ax.set_xlabel("Written Form")
    ax.legend(title="Script", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_dir / "script_composition.png", dpi=150)
    plt.close()

    print(f"\nSaved EDA plots to {out_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA on BanglaKnight safety dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eda"))
    parser.add_argument("--phase", type=str, default="dev-test", choices=["dev-test", "test"])
    args = parser.parse_args()
    run_eda(args.data_dir, args.out_dir, args.phase)


if __name__ == "__main__":
    main()
