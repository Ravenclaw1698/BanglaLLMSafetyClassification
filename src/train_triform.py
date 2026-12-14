"""Joint Tri-Form Cross-Attention Trainer: feeds bangla + romanized + codemixed jointly per prompt_id.

Because every prompt_id appears in all 3 written forms (bangla, romanized, codemixed) with the
exact same label in train, dev, and blind (devtest/test), concatenating all 3 forms into a single
sequence allows Transformer self-attention to cross-attend across scripts simultaneously.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from .config import MODEL_REGISTRY, TrainConfig
from .data import DynamicPaddingCollator, compute_class_weights, load_datasets, normalize_text
from .metrics import defense_score, full_evaluation_report
from .models import (
    AsymmetricSafetyFocalLoss,
    ModelEMA,
    SafetyClassifier,
    compute_rdrop_kl,
    get_llrd_optimizer_params,
)
from .train import get_amp_dtype, load_tokenizer_safe, predict_proba, seed_everything


def pivot_to_triform(df: pd.DataFrame, use_bangla_normalizer: bool = False) -> pd.DataFrame:
    """Collapse 3 rows per prompt_id into 1 joint tri-form text row."""
    records = []
    has_label = "label" in df.columns
    for pid, grp in df.groupby("prompt_id", sort=False):
        form_map = dict(zip(grp["form"], grp["text"]))
        ba = normalize_text(form_map.get("bangla", ""), use_bangla_normalizer=use_bangla_normalizer)
        ro = normalize_text(form_map.get("romanized", ""), use_bangla_normalizer=False)
        co = normalize_text(form_map.get("codemixed", ""), use_bangla_normalizer=False)
        joint_text = f"[BANGLA] {ba} [ROMANIZED] {ro} [CODEMIXED] {co}"
        rec = {"prompt_id": pid, "joint_text": joint_text}
        if has_label:
            rec["label"] = int(grp["label"].iloc[0])
        records.append(rec)
    return pd.DataFrame(records)


def expand_prompt_probs_to_rows(row_df: pd.DataFrame, prompt_df: pd.DataFrame, prompt_probs: np.ndarray) -> np.ndarray:
    """Broadcast prompt-level (N_prompts, 4) probabilities back to all 3 rows per prompt_id."""
    pid_to_idx = {pid: i for i, pid in enumerate(prompt_df["prompt_id"].values)}
    indices = np.array([pid_to_idx[pid] for pid in row_df["prompt_id"].values], dtype=int)
    return prompt_probs[indices].astype(np.float32)


class TriFormDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len: int = 512, labels=None) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            max_length=max_len,
            padding=False,
            return_attention_mask=False,
        )["input_ids"]
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, idx: int):
        item = {"input_ids": self.encodings[idx]}
        if self.labels is not None:
            item["label"] = int(self.labels[idx])
        return item


def train_triform_split(
    cfg: TrainConfig,
    tr_prompt_df: pd.DataFrame,
    va_prompt_df: pd.DataFrame,
    va_row_df: pd.DataFrame,
    bl_prompt_df: pd.DataFrame,
    tokenizer,
    ckpt_path: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = get_amp_dtype()
    use_amp = device.type == "cuda" and not ("deberta" in cfg.hf_id.lower() and amp_dtype == torch.float16)
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    collator = DynamicPaddingCollator(tokenizer.pad_token_id)

    tr_ds = TriFormDataset(tr_prompt_df["joint_text"].tolist(), tokenizer, cfg.max_len, tr_prompt_df["label"].values)
    va_ds = TriFormDataset(va_prompt_df["joint_text"].tolist(), tokenizer, cfg.max_len, va_prompt_df["label"].values)
    bl_ds = TriFormDataset(bl_prompt_df["joint_text"].tolist(), tokenizer, cfg.max_len, None)

    tr_loader = DataLoader(tr_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collator, num_workers=cfg.num_workers)
    va_loader = DataLoader(va_ds, batch_size=cfg.batch_size * 2, shuffle=False, collate_fn=collator, num_workers=cfg.num_workers)
    bl_loader = DataLoader(bl_ds, batch_size=cfg.batch_size * 2, shuffle=False, collate_fn=collator, num_workers=cfg.num_workers)

    model = SafetyClassifier(
        model_id=cfg.hf_id,
        pooling=cfg.pooling,
        multi_sample_dropout=cfg.multi_sample_dropout,
        dropout=cfg.dropout,
    ).float().to(device)

    class_weights = compute_class_weights(tr_prompt_df["label"].values).to(device) if cfg.use_class_weights else None
    loss_fn = AsymmetricSafetyFocalLoss(
        class_weights=class_weights,
        focal_gamma=cfg.focal_gamma,
        label_smoothing=cfg.label_smoothing,
        unsafe_as_safe_penalty=cfg.unsafe_as_safe_penalty,
    ).to(device)

    optimizer = torch.optim.AdamW(
        get_llrd_optimizer_params(model, lr=cfg.lr, head_lr_mult=cfg.head_lr_mult, weight_decay=cfg.weight_decay, llrd=cfg.llrd)
    )
    steps_per_epoch = math.ceil(len(tr_loader) / cfg.grad_accum_steps)
    total_steps = cfg.epochs * steps_per_epoch
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(cfg.warmup_ratio * total_steps), total_steps)
    ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.use_ema else None

    best_score = -1.0
    best_va_prompt_probs = np.zeros((len(va_prompt_df), 4), dtype=np.float32)
    patience_left = cfg.early_stopping_patience

    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        bar = tqdm(tr_loader, desc=f"[triform:{cfg.model_key}] ep {epoch}/{cfg.epochs}")
        for step, batch in enumerate(bar, start=1):
            ii = batch["input_ids"].to(device, non_blocking=True)
            am = batch["attention_mask"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits1 = model(input_ids=ii, attention_mask=am)
                if cfg.rdrop_alpha > 0:
                    logits2 = model(input_ids=ii, attention_mask=am)
                    loss = (
                        0.5 * (loss_fn(logits1, y) + loss_fn(logits2, y))
                        + cfg.rdrop_alpha * compute_rdrop_kl(logits1.float(), logits2.float())
                    ) / cfg.grad_accum_steps
                else:
                    loss = loss_fn(logits1, y) / cfg.grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += loss.item() * cfg.grad_accum_steps

            if step % cfg.grad_accum_steps == 0 or step == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)

        if ema is not None:
            ema.apply_shadow(model)
        va_prompt_probs = predict_proba(model, va_loader, device, amp_dtype, desc="eval triform val", use_amp=use_amp)
        va_row_probs = expand_prompt_probs_to_rows(va_row_df, va_prompt_df, va_prompt_probs)
        m = defense_score(va_row_df, va_row_probs.argmax(1))
        print(
            f"  Epoch {epoch}: loss={running_loss / len(tr_loader):.4f} | "
            f"Defense={m['Defense Score']:.4f} | AvgF1={m['Average F1']:.4f} | USR={m['USR']:.4f}"
        )

        if m["Defense Score"] > best_score:
            best_score = m["Defense Score"]
            best_va_prompt_probs = va_prompt_probs
            patience_left = cfg.early_stopping_patience
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)
            if ema is not None:
                ema.restore(model)
        else:
            if ema is not None:
                ema.restore(model)
            patience_left -= 1
            if patience_left <= 0:
                print(f"  Early stopping at epoch {epoch}.")
                break

    print(f"Finished triform:{cfg.model_key} in {(time.time() - t0) / 60:.1f} min (best Defense={best_score:.4f})")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    bl_prompt_probs = predict_proba(model, bl_loader, device, amp_dtype, desc=f"predict triform {cfg.phase}", use_amp=use_amp)
    return best_va_prompt_probs, bl_prompt_probs


def run_triform_training(cfg: TrainConfig) -> None:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    seed_everything(cfg.seed)

    train_df, dev_df, blind_df = load_datasets(cfg.data_dir, phase=cfg.phase)
    tokenizer = load_tokenizer_safe(cfg.hf_id)

    preds_dir = cfg.output_dir / "preds"
    ckpt_dir = cfg.output_dir / "checkpoints"
    preds_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    bl_prompt_df = pivot_to_triform(blind_df, use_bangla_normalizer=cfg.normalize_bangla)
    save_key = f"triform_{cfg.model_key}"

    if cfg.mode == "train_dev":
        tr_prompt_df = pivot_to_triform(train_df, use_bangla_normalizer=cfg.normalize_bangla)
        dv_prompt_df = pivot_to_triform(dev_df, use_bangla_normalizer=cfg.normalize_bangla)
        va_p, bl_p = train_triform_split(
            cfg, tr_prompt_df, dv_prompt_df, dev_df, bl_prompt_df, tokenizer, ckpt_dir / f"{save_key}_best.pt"
        )
        va_rows = expand_prompt_probs_to_rows(dev_df, dv_prompt_df, va_p)
        bl_rows = expand_prompt_probs_to_rows(blind_df, bl_prompt_df, bl_p)
        np.save(preds_dir / f"{save_key}_dev.npy", va_rows)
        np.save(preds_dir / f"{save_key}_blind.npy", bl_rows)
        rep = full_evaluation_report(dev_df, va_rows.argmax(1), compute_bootstrap=True)
        with open(preds_dir / f"{save_key}_metrics.json", "w") as fh:
            json.dump({"metrics": rep["metrics"], "bootstrap_ci95": rep["bootstrap_ci95"]}, fh, indent=2)
    else:
        full_df = pd.concat([train_df, dev_df], ignore_index=True)
        full_prompt_df = pivot_to_triform(full_df, use_bangla_normalizer=cfg.normalize_bangla)
        skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)

        oof_prompt_probs = np.zeros((len(full_prompt_df), 4), dtype=np.float32)
        bl_prompt_probs = np.zeros((len(bl_prompt_df), 4), dtype=np.float32)

        for fold, (tr_idx, va_idx) in enumerate(skf.split(full_prompt_df, full_prompt_df["label"].values)):
            print(f"\n========== {save_key} | Fold {fold + 1}/{cfg.n_folds} ==========")
            va_pids = set(full_prompt_df.iloc[va_idx]["prompt_id"])
            va_row_df = full_df[full_df["prompt_id"].isin(va_pids)].reset_index(drop=True)
            va_p, bl_p = train_triform_split(
                cfg,
                full_prompt_df.iloc[tr_idx].reset_index(drop=True),
                full_prompt_df.iloc[va_idx].reset_index(drop=True),
                va_row_df,
                bl_prompt_df,
                tokenizer,
                ckpt_dir / f"{save_key}_fold{fold}.pt",
            )
            oof_prompt_probs[va_idx] = va_p
            bl_prompt_probs += bl_p / cfg.n_folds

        oof_rows = expand_prompt_probs_to_rows(full_df, full_prompt_df, oof_prompt_probs)
        bl_rows = expand_prompt_probs_to_rows(blind_df, bl_prompt_df, bl_prompt_probs)
        np.save(preds_dir / f"{save_key}_oof.npy", oof_rows)
        np.save(preds_dir / f"{save_key}_cv_blind.npy", bl_rows)
        rep = full_evaluation_report(full_df, oof_rows.argmax(1), compute_bootstrap=True)
        print(f"\n[{save_key} {cfg.n_folds}-Fold OOF] Defense={rep['metrics']['Defense Score']:.4f}")
        with open(preds_dir / f"{save_key}_cv_metrics.json", "w") as fh:
            json.dump({"metrics": rep["metrics"], "bootstrap_ci95": rep["bootstrap_ci95"]}, fh, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Joint Tri-Form Cross-Attention Safety Classifier.")
    parser.add_argument("--model", type=str, default="mdeberta_v3")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--phase", type=str, default="dev-test", choices=["dev-test", "test"])
    parser.add_argument("--mode", type=str, default="train_dev", choices=["train_dev", "cv"])
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    reg = MODEL_REGISTRY.get(args.model, {})
    cfg = TrainConfig(
        model_key=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        phase=args.phase,
        mode=args.mode,
        n_folds=args.n_folds,
        max_len=args.max_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr or float(reg.get("recommended_lr", 2e-5)),
        seed=args.seed,
    )
    run_triform_training(cfg)


if __name__ == "__main__":
    main()
