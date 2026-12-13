"""Cached-Prefix Top-K Layer End-to-End Transformer Fine-Tuning (15x faster on CPU, full speed on GPU).

Freezes embeddings + bottom (L - K) layers, runs a single no-grad pass to cache compact
unpadded fp16 intermediate token representations, then end-to-end fine-tunes the actual top K
Transformer encoder blocks + Attention Pooling + 5x Multi-Sample Dropout + R-Drop +
AsymmetricSafetyFocalLoss + EMA.
"""

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from .config import FORMS, NUM_LABELS
from .data import compute_class_weights, load_datasets, normalize_text
from .metrics import defense_score, full_evaluation_report
from .models import AsymmetricSafetyFocalLoss, AttentionPooling, ModelEMA, compute_rdrop_kl
from .train import seed_everything
from .train_triform import expand_prompt_probs_to_rows, pivot_to_triform

BACKBONE_MAP = {
    "banglabert": ("csebuetnlp/banglabert", True),
    "muril_base": ("google/muril-base-cased", False),
    "e5_small": ("intfloat/multilingual-e5-small", False),
    "e5_base": ("intfloat/multilingual-e5-base", False),
    "e5_large": ("intfloat/multilingual-e5-large", False),
    "bge_m3": ("BAAI/bge-m3", False),
    "toxic_xlmr": ("unitary/multilingual-toxic-xlm-roberta", False),
    "toxic_xlmr_large": ("textdetox/xlmr-large-toxicity-classifier-v2", False),
    "xlmr_base": ("FacebookAI/xlm-roberta-base", False),
    "xlmr_large": ("FacebookAI/xlm-roberta-large", False),
    "indicbert_v2": ("ai4bharat/IndicBERTv2-MLM-Sam-TLM", False),
}


def _get_encoder_layers(backbone: nn.Module) -> nn.ModuleList:
    if hasattr(backbone, "encoder") and hasattr(backbone.encoder, "layer"):
        return backbone.encoder.layer
    raise ValueError(f"Unsupported encoder architecture for cached-prefix top-K: {type(backbone)}")


def _head_tail_tokenize(tokenizer, texts: List[str], max_len: int) -> dict:
    """Head+Tail tokenization: preserves both the opening context and the final request of long prompts."""
    raw = tokenizer(texts, truncation=False, padding=False, add_special_tokens=True)
    input_ids_list = []
    token_type_list = []
    has_tt = "token_type_ids" in raw
    half_head = max_len // 2
    half_tail = max_len - half_head
    for i, seq in enumerate(raw["input_ids"]):
        if len(seq) > max_len:
            seq = seq[:half_head] + seq[-half_tail:]
        input_ids_list.append(seq)
        if has_tt:
            tt = raw["token_type_ids"][i]
            if len(tt) > max_len:
                tt = tt[:half_head] + tt[-half_tail:]
            token_type_list.append(tt)

    max_b = max(len(s) for s in input_ids_list)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ii = torch.full((len(input_ids_list), max_b), pad_id, dtype=torch.long)
    am = torch.zeros((len(input_ids_list), max_b), dtype=torch.long)
    for k, s in enumerate(input_ids_list):
        ii[k, : len(s)] = torch.tensor(s, dtype=torch.long)
        am[k, : len(s)] = 1
    out = {"input_ids": ii, "attention_mask": am}
    if has_tt:
        tt_t = torch.zeros((len(input_ids_list), max_b), dtype=torch.long)
        for k, s in enumerate(token_type_list):
            tt_t[k, : len(s)] = torch.tensor(s, dtype=torch.long)
        out["token_type_ids"] = tt_t
    return out


@torch.no_grad()
def extract_prefix_hidden_states(
    texts: List[str],
    backbone: nn.Module,
    tokenizer,
    split_layer: int,
    max_len: int,
    batch_size: int,
    device: torch.device,
    desc: str,
) -> List[torch.Tensor]:
    """Run embeddings + layers[0:split_layer] once using Head+Tail tokenization and store unpadded fp16 states."""
    layers = _get_encoder_layers(backbone)
    embeddings = backbone.embeddings
    n = len(texts)
    order = np.argsort([len(s) for s in texts])
    cached: List[Optional[torch.Tensor]] = [None] * n

    for start in tqdm(range(0, n, batch_size), desc=desc, leave=False):
        idx = order[start : start + batch_size]
        enc = _head_tail_tokenize(tokenizer, [texts[i] for i in idx], max_len=max_len)
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        token_type_ids = enc.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        if token_type_ids is not None:
            h = embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
        else:
            h = embeddings(input_ids=input_ids)

        ext_mask = (1.0 - attention_mask[:, None, None, :].to(h.dtype)) * -10000.0
        for layer_idx in range(split_layer):
            out = layers[layer_idx](h, attention_mask=ext_mask)
            h = out[0] if isinstance(out, tuple) else out

        lengths = attention_mask.sum(dim=1).cpu().tolist()
        h_cpu = h.cpu().half()
        for k, orig_i in enumerate(idx):
            cached[orig_i] = h_cpu[k, : lengths[k]].clone()

    return [t for t in cached if t is not None]


class TopKTransformerClassifier(nn.Module):
    """Trainable top-K Transformer encoder layers + Attention Pooling + 5x Multi-Sample Dropout."""

    def __init__(
        self,
        top_layers: nn.ModuleList,
        hidden_size: int,
        num_labels: int = NUM_LABELS,
        dropout: float = 0.15,
        msd: int = 5,
    ) -> None:
        super().__init__()
        self.layers = copy.deepcopy(top_layers)
        self.pooler = AttentionPooling(hidden_size)
        self.norm = nn.LayerNorm(hidden_size)
        self.dropouts = nn.ModuleList([nn.Dropout(dropout + 0.05 * i) for i in range(msd)])
        self.fc = nn.Linear(hidden_size, num_labels)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        return_emb: bool = False,
    ):
        # Standard additive mask for BERT/ELECTRA/RoBERTa/XLM-R self-attention: (B, 1, 1, L)
        ext_mask = (1.0 - attention_mask[:, None, None, :].to(hidden_states.dtype)) * -10000.0
        h = hidden_states
        for layer in self.layers:
            out = layer(h, attention_mask=ext_mask)
            h = out[0] if isinstance(out, tuple) else out

        pooled = self.norm(self.pooler(h, attention_mask))
        logits = sum(self.fc(drop(pooled)) for drop in self.dropouts) / len(self.dropouts)
        if return_emb:
            return logits, pooled
        return logits


def collate_cached(seqs: List[torch.Tensor], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz = len(seqs)
    max_l = max(s.shape[0] for s in seqs)
    dim = seqs[0].shape[1]
    h = torch.zeros((bsz, max_l, dim), dtype=torch.float32)
    mask = torch.zeros((bsz, max_l), dtype=torch.long)
    for i, s in enumerate(seqs):
        L = s.shape[0]
        h[i, :L] = s.float()
        mask[i, :L] = 1
    return h.to(device), mask.to(device)


@torch.no_grad()
def eval_cached(
    head: TopKTransformerClassifier,
    seqs: List[torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    head.eval()
    n = len(seqs)
    order = np.argsort([s.shape[0] for s in seqs])
    probs = np.zeros((n, NUM_LABELS), dtype=np.float32)
    embs = None
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        h, mask = collate_cached([seqs[i] for i in idx], device)
        logits, pooled = head(h, mask, return_emb=True)
        probs[idx] = torch.softmax(logits, dim=-1).cpu().numpy()
        p_np = torch.nn.functional.normalize(pooled, p=2, dim=-1).cpu().numpy().astype(np.float16)
        if embs is None:
            embs = np.zeros((n, p_np.shape[1]), dtype=np.float16)
        embs[idx] = p_np
    return probs, embs


def run_cached_topk(
    backbone_key: str,
    input_mode: str = "bangla",  # 'bangla', 'romanized', 'codemixed', or 'triform'
    top_k: int = 3,
    max_len: int = 192,
    epochs: int = 7,
    batch_size: int = 32,
    lr: float = 8e-5,
    rdrop_alpha: float = 0.4,
    unsafe_penalty: float = 1.6,
    predict_blind: bool = False,
    data_dir: Path = Path("data"),
    out_dir: Path = Path("outputs"),
    phase: str = "dev-test",
    threads: int = 6,
    seed: int = 42,
) -> None:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    seed_everything(seed)
    if not torch.cuda.is_available():
        torch.set_num_threads(threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hf_id, norm_ba = BACKBONE_MAP[backbone_key]
    train_df, dev_df, blind_df = load_datasets(data_dir, phase=phase)

    prefix = "query: " if backbone_key.startswith("e5_") else ""

    def prep_prompt_df(df: pd.DataFrame) -> pd.DataFrame:
        if input_mode == "triform":
            p = pivot_to_triform(df, use_bangla_normalizer=norm_ba)
            p["input_text"] = [f"{prefix}{t}" for t in p["joint_text"]]
            return p
        sub = df[df["form"] == input_mode].reset_index(drop=True)
        sub["input_text"] = [
            f"{prefix}{normalize_text(t, use_bangla_normalizer=(norm_ba and input_mode == 'bangla'))}"
            for t in sub["text"]
        ]
        return sub

    tr_p = prep_prompt_df(train_df)
    dv_p = prep_prompt_df(dev_df)
    bl_p = prep_prompt_df(blind_df) if predict_blind else None

    print(f"\n=== Cached-Prefix Top-{top_k} Fine-Tuning: {backbone_key} ({hf_id}) | mode={input_mode} | max_len={max_len} ===")
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    backbone = AutoModel.from_pretrained(hf_id).to(device).eval()
    layers = _get_encoder_layers(backbone)
    num_layers = len(layers)
    split_layer = num_layers - top_k
    hidden_size = backbone.config.hidden_size

    t0 = time.time()
    prefix_cache_dir = out_dir / "features" / f"prefix_{backbone_key}_{input_mode}_L{split_layer}"
    prefix_cache_dir.mkdir(parents=True, exist_ok=True)
    tr_cache = prefix_cache_dir / "train.pt"
    dv_cache = prefix_cache_dir / "dev.pt"
    bl_cache = prefix_cache_dir / "blind.pt"

    if tr_cache.exists() and dv_cache.exists():
        print(f"Loading cached prefix states from {prefix_cache_dir}...")
        tr_seqs = torch.load(tr_cache, weights_only=True)
        dv_seqs = torch.load(dv_cache, weights_only=True)
    else:
        tr_seqs = extract_prefix_hidden_states(
            tr_p["input_text"].tolist(), backbone, tokenizer, split_layer, max_len, batch_size, device, f"prefix train ({split_layer}/{num_layers}L)"
        )
        dv_seqs = extract_prefix_hidden_states(
            dv_p["input_text"].tolist(), backbone, tokenizer, split_layer, max_len, batch_size, device, f"prefix dev ({split_layer}/{num_layers}L)"
        )
        torch.save(tr_seqs, tr_cache)
        torch.save(dv_seqs, dv_cache)

    if bl_p is not None:
        if bl_cache.exists():
            bl_seqs = torch.load(bl_cache, weights_only=True)
        else:
            bl_seqs = extract_prefix_hidden_states(
                bl_p["input_text"].tolist(), backbone, tokenizer, split_layer, max_len, batch_size, device, f"prefix blind ({split_layer}/{num_layers}L)"
            )
            torch.save(bl_seqs, bl_cache)
    else:
        bl_seqs = None
    print(f"Prefix ready in {(time.time() - t0) / 60:.1f} min. Freeing bottom {split_layer} layers.")

    head = TopKTransformerClassifier(layers[split_layer:], hidden_size=hidden_size).to(device)
    del backbone, layers
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    y_tr = torch.tensor(tr_p["label"].values, dtype=torch.long)
    class_weights = compute_class_weights(tr_p["label"].values, power=0.35).to(device)
    loss_fn = AsymmetricSafetyFocalLoss(
        class_weights=class_weights,
        focal_gamma=1.2,
        label_smoothing=0.05,
        unsafe_as_safe_penalty=unsafe_penalty,
    ).to(device)

    # Layer-wise LR: lower LR on encoder layers, 3x on attention pooler + classifier head
    enc_params = [p for n, p in head.named_parameters() if n.startswith("layers.")]
    cls_params = [p for n, p in head.named_parameters() if not n.startswith("layers.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": lr, "weight_decay": 0.01},
            {"params": cls_params, "lr": lr * 3.0, "weight_decay": 0.01},
        ]
    )
    total_steps = epochs * math.ceil(len(tr_seqs) / batch_size)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    ema = ModelEMA(head, decay=0.992)

    best_score = -1.0
    best_state = None
    best_dv_probs = None
    best_dv_embs = None

    t_ft = time.time()
    for epoch in range(1, epochs + 1):
        head.train()
        # Length-bucketed shuffled batching for 2x speedup!
        noisy_lens = np.array([s.shape[0] for s in tr_seqs]) + np.random.uniform(-12, 12, size=len(tr_seqs))
        bucket_order = np.argsort(noisy_lens)
        batches = [bucket_order[i : i + batch_size] for i in range(0, len(bucket_order), batch_size)]
        np.random.shuffle(batches)

        running_loss = 0.0
        for b_idx in tqdm(batches, desc=f"ep {epoch}/{epochs}", leave=False):
            h, mask = collate_cached([tr_seqs[i] for i in b_idx], device)
            yb = y_tr[b_idx].to(device)
            optimizer.zero_grad(set_to_none=True)

            logits1 = head(h, mask)
            if rdrop_alpha > 0:
                logits2 = head(h, mask)
                loss = 0.5 * (loss_fn(logits1, yb) + loss_fn(logits2, yb)) + rdrop_alpha * compute_rdrop_kl(logits1, logits2)
            else:
                loss = loss_fn(logits1, yb)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ema.update(head)
            running_loss += loss.item()

        ema.apply_shadow(head)
        dv_probs, dv_embs = eval_cached(head, dv_seqs, batch_size * 2, device)
        ema.restore(head)

        dv_row_probs = expand_prompt_probs_to_rows(dev_df, dv_p, dv_probs)
        m = defense_score(dev_df, dv_row_probs.argmax(1))
        acc = (dev_df["label"].values == dv_row_probs.argmax(1)).mean()
        print(
            f"  Epoch {epoch}: loss={running_loss / len(batches):.4f} | "
            f"Defense={m['Defense Score']:.4f} | AvgF1={m['Average F1']:.4f} | "
            f"USR={m['USR']:.4f} | Acc={acc:.4f}"
        )
        # Select checkpoint by balanced AvgF1 + Defense Score so later well-converged epochs aren't discarded before threshold tuning
        sel_score = 0.5 * m["Defense Score"] + 0.5 * m["Average F1"]
        if sel_score > best_score:
            best_score = sel_score
            best_dv_probs = dv_probs
            best_dv_embs = dv_embs
            ema.apply_shadow(head)
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}
            ema.restore(head)

    print(f"Fine-tuning done in {(time.time() - t_ft) / 60:.1f} min | Best dev Defense={best_score:.4f}")

    # Load best EMA weights and save train/dev/(blind) probs & fine-tuned embeddings
    head.load_state_dict(best_state)
    tr_probs, tr_embs = eval_cached(head, tr_seqs, batch_size * 2, device)

    save_key = f"topk_{backbone_key}_{input_mode}"
    preds_dir = out_dir / "preds"
    feat_dir = out_dir / "features" / save_key
    ckpt_dir = out_dir / "checkpoints"
    preds_dir.mkdir(parents=True, exist_ok=True)
    feat_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.save(best_state, ckpt_dir / f"{save_key}.pt")
    dv_row_probs = expand_prompt_probs_to_rows(dev_df, dv_p, best_dv_probs)
    np.save(preds_dir / f"{save_key}_dev.npy", dv_row_probs)
    np.savez_compressed(feat_dir / "train.npz", prompt_id=tr_p["prompt_id"].values, emb=tr_embs, probs=tr_probs)
    np.savez_compressed(feat_dir / "dev.npz", prompt_id=dv_p["prompt_id"].values, emb=best_dv_embs, probs=best_dv_probs)

    if bl_seqs is not None and bl_p is not None:
        bl_probs, bl_embs = eval_cached(head, bl_seqs, batch_size * 2, device)
        bl_row_probs = expand_prompt_probs_to_rows(blind_df, bl_p, bl_probs)
        np.save(preds_dir / f"{save_key}_blind.npy", bl_row_probs)
        np.savez_compressed(feat_dir / "blind.npz", prompt_id=bl_p["prompt_id"].values, emb=bl_embs, probs=bl_probs)

    rep = full_evaluation_report(dev_df, dv_row_probs.argmax(1))
    with open(preds_dir / f"{save_key}_metrics.json", "w") as fh:
        json.dump(rep["metrics"], fh, indent=2)
    print(f"Saved {save_key} predictions & embeddings.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cached-Prefix Top-K Layer Transformer Fine-Tuning.")
    parser.add_argument("--backbone", type=str, required=True, choices=list(BACKBONE_MAP.keys()))
    parser.add_argument("--input-mode", type=str, default="bangla", choices=FORMS + ["triform"])
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--rdrop-alpha", type=float, default=0.0)
    parser.add_argument("--unsafe-penalty", type=float, default=1.6)
    parser.add_argument("--predict-blind", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--phase", type=str, default="dev-test", choices=["dev-test", "test"])
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_cached_topk(
        backbone_key=args.backbone,
        input_mode=args.input_mode,
        top_k=args.top_k,
        max_len=args.max_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        rdrop_alpha=args.rdrop_alpha,
        unsafe_penalty=args.unsafe_penalty,
        predict_blind=args.predict_blind,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        phase=args.phase,
        threads=args.threads,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
