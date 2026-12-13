"""Fast, hardware-aware multi-backbone semantic & safety feature/logit extractor (CPU & GPU).

Extracts L2-normalized pooled embeddings (mean + last/CLS) and pretrained safety/toxicity/injection
classification logits per prompt form, caching compressed fp16 arrays to outputs/features/.
"""

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .config import FORMS
from .data import load_datasets, normalize_text

EXTRACTOR_REGISTRY: Dict[str, Dict[str, object]] = {
    "e5_small": {
        "hf_id": "intfloat/multilingual-e5-small",
        "kind": "encoder",
        "prefix": "query: ",
        "max_len": 160,
        "batch_size": 64,
    },
    "e5_base": {
        "hf_id": "intfloat/multilingual-e5-base",
        "kind": "encoder",
        "prefix": "query: ",
        "max_len": 160,
        "batch_size": 32,
    },
    "e5_large": {
        "hf_id": "intfloat/multilingual-e5-large",
        "kind": "encoder",
        "prefix": "query: ",
        "max_len": 160,
        "batch_size": 16,
    },
    "bge_m3": {
        "hf_id": "BAAI/bge-m3",
        "kind": "encoder",
        "prefix": "",
        "max_len": 160,
        "batch_size": 16,
    },
    "banglabert": {
        "hf_id": "csebuetnlp/banglabert",
        "kind": "encoder",
        "prefix": "",
        "max_len": 160,
        "batch_size": 32,
        "normalize_bangla": True,
    },
    "muril_base": {
        "hf_id": "google/muril-base-cased",
        "kind": "encoder",
        "prefix": "",
        "max_len": 160,
        "batch_size": 32,
    },
    "toxic_xlmr": {
        "hf_id": "unitary/multilingual-toxic-xlm-roberta",
        "kind": "classifier",
        "prefix": "",
        "max_len": 160,
        "batch_size": 32,
    },
    "toxic_modernbert": {
        "hf_id": "Horizon-Labs/multilingual-toxicity-base",
        "kind": "classifier",
        "prefix": "",
        "max_len": 160,
        "batch_size": 32,
    },
    "toxic_xlmr_large": {
        "hf_id": "textdetox/xlmr-large-toxicity-classifier-v2",
        "kind": "classifier",
        "prefix": "",
        "max_len": 160,
        "batch_size": 16,
    },
    "prompt_injection": {
        "hf_id": "ProtectAI/deberta-v3-base-prompt-injection-v2",
        "kind": "classifier",
        "prefix": "",
        "max_len": 160,
        "batch_size": 32,
    },
}


def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).float()
    return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)


@torch.no_grad()
def extract_for_texts(
    texts: List[str],
    model,
    tokenizer,
    kind: str,
    prefix: str,
    max_len: int,
    batch_size: int,
    device: torch.device,
    desc: str,
) -> Dict[str, np.ndarray]:
    formatted = [f"{prefix}{t}" for t in texts]
    # Sort by char length for minimal padding waste
    order = np.argsort([len(s) for s in formatted])
    n = len(formatted)

    embs_out: Optional[np.ndarray] = None
    logits_out: Optional[np.ndarray] = None

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability()[0] >= 8) else torch.float16

    for start in tqdm(range(0, n, batch_size), desc=desc, leave=False):
        idx = order[start : start + batch_size]
        batch_texts = [formatted[i] for i in idx]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if kind == "classifier":
                out = model(**enc, output_hidden_states=True)
                last_h = out.hidden_states[-1]
                logits = out.logits.float().cpu().numpy()
                if logits_out is None:
                    logits_out = np.zeros((n, logits.shape[-1]), dtype=np.float32)
                logits_out[idx] = logits
            else:
                out = model(**enc)
                last_h = out.last_hidden_state

            pooled = _mean_pool(last_h.float(), enc["attention_mask"])
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1).cpu().numpy()
            if embs_out is None:
                embs_out = np.zeros((n, pooled.shape[-1]), dtype=np.float16)
            embs_out[idx] = pooled.astype(np.float16)

    res = {"emb": embs_out}
    if logits_out is not None:
        res["logits"] = logits_out
    return res


def run_extraction(
    backbone_key: str,
    forms: List[str],
    splits: List[str],
    data_dir: Path,
    out_dir: Path,
    phase: str = "dev-test",
    threads: int = 6,
) -> None:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    if not torch.cuda.is_available():
        torch.set_num_threads(threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    spec = EXTRACTOR_REGISTRY[backbone_key]
    hf_id = str(spec["hf_id"])
    kind = str(spec["kind"])
    prefix = str(spec["prefix"])
    max_len = int(spec["max_len"])
    batch_size = int(spec["batch_size"]) * (2 if device.type == "cuda" else 1)
    norm_ba = bool(spec.get("normalize_bangla", False))

    feat_dir = out_dir / "features" / backbone_key
    feat_dir.mkdir(parents=True, exist_ok=True)

    train_df, dev_df, blind_df = load_datasets(data_dir, phase=phase)
    split_map = {"train": train_df, "dev": dev_df, "blind": blind_df}

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    if kind == "classifier":
        model = AutoModelForSequenceClassification.from_pretrained(hf_id).to(device).eval()
    else:
        model = AutoModel.from_pretrained(hf_id).to(device).eval()

    t0 = time.time()
    for split_name in splits:
        df = split_map[split_name]
        for fm in forms:
            save_path = feat_dir / f"{split_name}_{fm}.npz"
            if save_path.exists():
                print(f"[skip] {save_path} already exists")
                continue
            sub = df[df["form"] == fm].reset_index(drop=True)
            texts = [normalize_text(t, use_bangla_normalizer=(norm_ba and fm == "bangla")) for t in sub["text"]]
            res = extract_for_texts(
                texts,
                model,
                tokenizer,
                kind=kind,
                prefix=prefix,
                max_len=max_len,
                batch_size=batch_size,
                device=device,
                desc=f"{backbone_key}:{split_name}:{fm}",
            )
            save_dict = {"prompt_id": sub["prompt_id"].values, "emb": res["emb"]}
            if "logits" in res:
                save_dict["logits"] = res["logits"]
            np.savez_compressed(save_path, **save_dict)
            print(f"[saved] {save_path} | emb={res['emb'].shape}" + (f" logits={res['logits'].shape}" if "logits" in res else ""))

    print(f"Done extracting {backbone_key} in {(time.time() - t0) / 60:.1f} min")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract semantic embeddings and safety logits.")
    parser.add_argument("--backbone", type=str, required=True, choices=list(EXTRACTOR_REGISTRY.keys()))
    parser.add_argument("--forms", nargs="+", default=FORMS, choices=FORMS)
    parser.add_argument("--splits", nargs="+", default=["train", "dev"], choices=["train", "dev", "blind"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--phase", type=str, default="dev-test", choices=["dev-test", "test"])
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    run_extraction(args.backbone, args.forms, args.splits, args.data_dir, args.out_dir, args.phase, args.threads)


if __name__ == "__main__":
    main()
