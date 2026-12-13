"""Data loading, Bangla normalization, leak-free StratifiedGroupKFold, and PyTorch Dataset."""

import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # Allow CPU-only EDA/baseline/ensemble scripts to run without PyTorch
    torch = None  # type: ignore
    Dataset = object  # type: ignore

# Optional official csebuetnlp normalizer (used if installed)
try:
    from normalizer import normalize as _buet_normalize  # type: ignore
except ImportError:
    _buet_normalize = None

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str, use_bangla_normalizer: bool = False) -> str:
    """Clean and normalize Bangla / Romanized / Code-mixed prompt text."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    if use_bangla_normalizer and _buet_normalize is not None:
        text = _buet_normalize(text)
    else:
        text = _ZERO_WIDTH_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def format_input_text(
    text: str,
    form: str,
    use_form_prefix: bool = True,
    use_bangla_normalizer: bool = False,
) -> str:
    """Optionally prepend written-form context tag and normalize text."""
    clean = normalize_text(text, use_bangla_normalizer=use_bangla_normalizer)
    if use_form_prefix:
        return f"[{form}] {clean}"
    return clean


def load_datasets(
    data_dir: Path,
    phase: str = "dev-test",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, dev, and blind (devtest or test) CSVs with safe missing-value handling."""
    data_dir = Path(data_dir)
    blind_file = {"dev-test": "devtest.csv", "test": "test.csv"}[phase]

    train = pd.read_csv(data_dir / "train.csv")
    dev = pd.read_csv(data_dir / "dev.csv")
    blind = pd.read_csv(data_dir / blind_file)

    for name, df in [("train", train), ("dev", dev), ("blind", blind)]:
        df["text"] = df["text"].fillna("").astype(str)
        df["form"] = df["form"].astype(str).str.strip().str.lower()
        df["prompt_id"] = df["prompt_id"].astype(str)
        if "label" in df.columns:
            df["label"] = df["label"].astype(int)

    return train, dev, blind


def make_stratified_group_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Create leak-free StratifiedGroupKFold assignments grouped strictly by prompt_id.

    Every prompt_id (all 3 forms: bangla, romanized, codemixed) stays in the exact same fold.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.full(len(df), -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(df, df["label"].values, groups=df["prompt_id"].values)
    ):
        folds[val_idx] = fold_idx
    assert (folds >= 0).all(), "Failed to assign all rows to a fold."
    return folds


def compute_class_weights(labels: np.ndarray, num_classes: int = 4, power: float = 0.5):
    """Compute smoothed inverse-frequency class weights: (N / (K * count_c)) ** power."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw_weights = len(labels) / (num_classes * counts)
    weights = np.power(raw_weights, power)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class SafetyDataset(Dataset):
    """PyTorch Dataset returning pre-tokenized input_ids and optional integer label."""

    def __init__(
        self,
        texts: List[str],
        forms: List[str],
        tokenizer,
        max_len: int = 256,
        labels: Optional[np.ndarray] = None,
        use_form_prefix: bool = True,
        use_bangla_normalizer: bool = False,
    ) -> None:
        formatted = [
            format_input_text(
                t,
                fm,
                use_form_prefix=use_form_prefix,
                use_bangla_normalizer=use_bangla_normalizer,
            )
            for t, fm in zip(texts, forms)
        ]
        self.encodings = tokenizer(
            formatted,
            truncation=True,
            max_length=max_len,
            padding=False,
            return_attention_mask=False,
        )["input_ids"]
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item: Dict[str, object] = {"input_ids": self.encodings[idx]}
        if self.labels is not None:
            item["label"] = int(self.labels[idx])
        return item


class DynamicPaddingCollator:
    """Pad each batch dynamically to the longest sequence in that batch."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, object]]) -> Dict[str, object]:
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

        for i, item in enumerate(batch):
            seq = item["input_ids"]
            L = len(seq)
            input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :L] = 1

        out = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "label" in batch[0]:
            out["labels"] = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        return out
