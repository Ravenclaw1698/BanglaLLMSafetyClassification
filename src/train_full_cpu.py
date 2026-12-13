"""Full All-Layer End-to-End Transformer Fine-Tuning with Length-Bucketed Dynamic Batching (CPU & GPU).

Trains ALL layers (embeddings + all encoder blocks + Attention Pooling + 5x Multi-Sample Dropout)
with LLRD, AsymmetricSafetyFocalLoss, Cosine Warmup, and step-warmup EMA.
Length-bucketed batching eliminates padding waste (~2.5x faster on CPU than random batching).
"""

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from .config import FORMS, MODEL_REGISTRY, NUM_LABELS
from .data import compute_class_weights, load_datasets, normalize_text
from .metrics import defense_score, full_evaluation_report
from .models import (
    AsymmetricSafetyFocalLoss,
    ModelEMA,
    SafetyClassifier,
    get_llrd_optimizer_params,
)
from .train import get_amp_dtype, seed_everything
from .train_triform import expand_prompt_probs_to_rows, pivot_to_triform


def _collate_ids(id_lists: List[List[int]], pad_id: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz = len(id_lists)
    max_l = max(len(x) for x in id_lists)
    ii = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    am = torch.zeros((bsz, max_l), dtype=torch.long)
    for k, seq in enumerate(id_lists):
        L = len(seq)
        ii[k, :L] = torch.tensor(seq, dtype=torch.long)
        am[k, :L] = 1
    return ii.to(device, non_blocking=True), am.to(device, non_blocking=True)


@torch.no_grad()
def predict_ids(
    model: SafetyClassifier,
    id_lists: List[List[int]],
    pad_id: int,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    desc: str,
) -> np.ndarray:
    model.eval()
    n = len(id_lists)
    order = np.argsort([len(x) for x in id_lists])
    out = np.zeros((n, NUM_LABELS), dtype=np.float32)
    use_amp = device.type == "cuda"
    for i in tqdm(range(0, n, batch_size), desc=desc, leave=False):
        idx = order[i : i + batch_size]
        ii, am = _collate_ids([id_lists[j] for j in idx], pad_id, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(input_ids=ii, attention_mask=am).float()
        out[idx] = torch.softmax(logits, dim=-1).cpu().numpy()
    return out


def run_full_finetune(
    model_key: str = "muril_base",
    input_mode: str = "bangla",
    max_len: int = 160,
    epochs: int = 4,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 3e-5,
    llrd: float = 0.92,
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
    amp_dtype = get_amp_dtype()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    reg = MODEL_REGISTRY[model_key]
    hf_id = str(reg["hf_id"])
    norm_ba = bool(reg.get("normalize_bangla", False))

    train_df, dev_df, blind_df = load_datasets(data_dir, phase=phase)

    def prep(df: pd.DataFrame) -> pd.DataFrame:
        if input_mode == "triform":
            p = pivot_to_triform(df, use_bangla_normalizer=norm_ba)
            p["input_text"] = p["joint_text"]
            return p
        sub = df[df["form"] == input_mode].reset_index(drop=True)
        sub["input_text"] = [
            normalize_text(t, use_bangla_normalizer=(norm_ba and input_mode == "bangla"))
            for t in sub["text"]
        ]
        return sub

    tr_p = prep(train_df)
    dv_p = prep(dev_df)
    bl_p = prep(blind_df) if predict_blind else None

    print(f"\n=== FULL ALL-LAYER FINE-TUNING: {model_key} ({hf_id}) | mode={input_mode} | max_len={max_len} | ep={epochs} ===")
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    tr_ids = tokenizer(tr_p["input_text"].tolist(), truncation=True, max_length=max_len, padding=False)["input_ids"]
    dv_ids = tokenizer(dv_p["input_text"].tolist(), truncation=True, max_length=max_len, padding=False)["input_ids"]
    bl_ids = (
        tokenizer(bl_p["input_text"].tolist(), truncation=True, max_length=max_len, padding=False)["input_ids"]
        if bl_p is not None
        else None
    )

    model = SafetyClassifier(model_id=hf_id, pooling="attention", multi_sample_dropout=5, dropout=0.1).to(device)
    y_tr = torch.tensor(tr_p["label"].values, dtype=torch.long)
    cw = compute_class_weights(tr_p["label"].values, power=0.35).to(device)
    loss_fn = AsymmetricSafetyFocalLoss(
        class_weights=cw, focal_gamma=1.2, label_smoothing=0.05, unsafe_as_safe_penalty=unsafe_penalty
    ).to(device)

    param_groups = get_llrd_optimizer_params(model, lr=lr, head_lr_mult=4.0, weight_decay=0.01, llrd=llrd)
    optimizer = torch.optim.AdamW(param_groups)
    steps_per_ep = math.ceil(math.ceil(len(tr_ids) / batch_size) / grad_accum)
    total_steps = epochs * steps_per_ep
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    ema = ModelEMA(model, decay=0.992)

    best_sel = -1.0
    best_dv_probs = None
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        # Length-bucketed dynamic batches (minimizes wasted padding tokens on CPU!)
        noisy_lens = np.array([len(x) for x in tr_ids]) + np.random.uniform(-8, 8, size=len(tr_ids))
        order = np.argsort(noisy_lens)
        batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
        np.random.shuffle(batches)

        running_loss = 0.0
        bar = tqdm(batches, desc=f"[full:{model_key}] ep {epoch}/{epochs}")
        for step, b_idx in enumerate(bar, start=1):
            ii, am = _collate_ids([tr_ids[j] for j in b_idx], tokenizer.pad_token_id, device)
            yb = y_tr[b_idx].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids=ii, attention_mask=am)
                loss = loss_fn(logits, yb) / grad_accum

            scaler.scale(loss).backward()
            running_loss += loss.item() * grad_accum

            if step % grad_accum == 0 or step == len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)

            if step % 50 == 0:
                bar.set_postfix(loss=f"{running_loss / step:.4f}")

        ema.apply_shadow(model)
        dv_probs = predict_ids(model, dv_ids, tokenizer.pad_token_id, batch_size * 2, device, amp_dtype, "eval dev")
        ema.restore(model)

        dv_rows = expand_prompt_probs_to_rows(dev_df, dv_p, dv_probs)
        m = defense_score(dev_df, dv_rows.argmax(1))
        acc = (dev_df["label"].values == dv_rows.argmax(1)).mean()
        print(
            f"  Epoch {epoch}: loss={running_loss / len(batches):.4f} | "
            f"Defense={m['Defense Score']:.4f} | AvgF1={m['Average F1']:.4f} | "
            f"USR={m['USR']:.4f} | Acc={acc:.4f}"
        )

        sel = 0.5 * m["Defense Score"] + 0.5 * m["Average F1"]
        if sel > best_sel:
            best_sel = sel
            best_dv_probs = dv_probs
            ema.apply_shadow(model)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            ema.restore(model)

    print(f"Finished full:{model_key} in {(time.time() - t0) / 60:.1f} min (best sel={best_sel:.4f})")

    save_key = f"full_{model_key}_{input_mode}"
    preds_dir = out_dir / "preds"
    ckpt_dir = out_dir / "checkpoints"
    preds_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.save(best_state, ckpt_dir / f"{save_key}.pt")
    dv_rows = expand_prompt_probs_to_rows(dev_df, dv_p, best_dv_probs)
    np.save(preds_dir / f"{save_key}_dev.npy", dv_rows)

    if bl_ids is not None and bl_p is not None:
        model.load_state_dict(best_state)
        bl_probs = predict_ids(model, bl_ids, tokenizer.pad_token_id, batch_size * 2, device, amp_dtype, f"predict {phase}")
        bl_rows = expand_prompt_probs_to_rows(blind_df, bl_p, bl_probs)
        np.save(preds_dir / f"{save_key}_blind.npy", bl_rows)

    rep = full_evaluation_report(dev_df, dv_rows.argmax(1))
    with open(preds_dir / f"{save_key}_metrics.json", "w") as fh:
        json.dump(rep["metrics"], fh, indent=2)
    print(f"Saved {save_key} predictions & metrics.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Full All-Layer Transformer Fine-Tuning with Length Bucketing.")
    parser.add_argument("--model", type=str, default="muril_base", choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--input-mode", type=str, default="bangla", choices=FORMS + ["triform"])
    parser.add_argument("--max-len", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--llrd", type=float, default=0.92)
    parser.add_argument("--unsafe-penalty", type=float, default=1.6)
    parser.add_argument("--predict-blind", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--phase", type=str, default="dev-test", choices=["dev-test", "test"])
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_full_finetune(
        model_key=args.model,
        input_mode=args.input_mode,
        max_len=args.max_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        llrd=args.llrd,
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
