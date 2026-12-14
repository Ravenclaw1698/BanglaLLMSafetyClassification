"""End-to-end Transformer fine-tuning pipeline (train/dev or 5-fold StratifiedGroupKFold CV)."""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from .config import MODEL_REGISTRY, TrainConfig
from .data import (
    DynamicPaddingCollator,
    SafetyDataset,
    compute_class_weights,
    load_datasets,
    make_stratified_group_folds,
)
from .metrics import defense_score, full_evaluation_report
from .models import (
    AsymmetricSafetyFocalLoss,
    ModelEMA,
    SafetyClassifier,
    compute_rdrop_kl,
    get_llrd_optimizer_params,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_amp_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def predict_proba(
    model: SafetyClassifier,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    desc: str = "predict",
    use_amp: bool = True,
) -> np.ndarray:
    model.eval()
    all_probs = []
    for batch in tqdm(loader, desc=desc, leave=False):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda" and use_amp)
        ):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
    return np.vstack(all_probs).astype(np.float32)


def load_tokenizer_safe(hf_id: str):
    """Avoid Colab transformers v5 tiktoken spm.model fallback crash on microsoft/mdeberta-v3-base."""
    fallbacks = {"microsoft/mdeberta-v3-base": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"}
    if hf_id in fallbacks:
        try:
            return AutoTokenizer.from_pretrained(fallbacks[hf_id], use_fast=True)
        except Exception:
            pass
    try:
        return AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    except Exception:
        return AutoTokenizer.from_pretrained(hf_id, use_fast=False)


def train_single_split(
    cfg: TrainConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    blind_df: pd.DataFrame,
    tokenizer,
    ckpt_path: Path,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Fine-tune one model on train_df, select best checkpoint by Defense Score on val_df."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = get_amp_dtype()
    use_amp = device.type == "cuda" and not ("deberta" in cfg.hf_id.lower() and amp_dtype == torch.float16)
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    collator = DynamicPaddingCollator(tokenizer.pad_token_id)

    train_ds = SafetyDataset(
        train_df["text"].tolist(),
        train_df["form"].tolist(),
        tokenizer,
        max_len=cfg.max_len,
        labels=train_df["label"].values,
        use_form_prefix=cfg.use_form_prefix,
        use_bangla_normalizer=cfg.normalize_bangla,
    )
    val_ds = SafetyDataset(
        val_df["text"].tolist(),
        val_df["form"].tolist(),
        tokenizer,
        max_len=cfg.max_len,
        labels=val_df["label"].values,
        use_form_prefix=cfg.use_form_prefix,
        use_bangla_normalizer=cfg.normalize_bangla,
    )
    blind_ds = SafetyDataset(
        blind_df["text"].tolist(),
        blind_df["form"].tolist(),
        tokenizer,
        max_len=cfg.max_len,
        labels=None,
        use_form_prefix=cfg.use_form_prefix,
        use_bangla_normalizer=cfg.normalize_bangla,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        collate_fn=collator,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    blind_loader = DataLoader(
        blind_ds,
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        collate_fn=collator,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = SafetyClassifier(
        model_id=cfg.hf_id,
        pooling=cfg.pooling,
        multi_sample_dropout=cfg.multi_sample_dropout,
        dropout=cfg.dropout,
    ).float().to(device)

    class_weights = (
        compute_class_weights(train_df["label"].values).to(device) if cfg.use_class_weights else None
    )
    loss_fn = AsymmetricSafetyFocalLoss(
        class_weights=class_weights,
        focal_gamma=cfg.focal_gamma,
        label_smoothing=cfg.label_smoothing,
        unsafe_as_safe_penalty=cfg.unsafe_as_safe_penalty,
    ).to(device)

    param_groups = get_llrd_optimizer_params(
        model,
        lr=cfg.lr,
        head_lr_mult=cfg.head_lr_mult,
        weight_decay=cfg.weight_decay,
        llrd=cfg.llrd,
    )
    optimizer = torch.optim.AdamW(param_groups)

    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum_steps)
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = int(cfg.warmup_ratio * total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_score = -1.0
    best_metrics: dict = {}
    best_val_probs = np.zeros((len(val_df), 4), dtype=np.float32)
    patience_left = cfg.early_stopping_patience
    ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.use_ema else None

    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        bar = tqdm(train_loader, desc=f"[{cfg.model_key}] epoch {epoch}/{cfg.epochs}")
        for step, batch in enumerate(bar, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                logits1 = model(input_ids=input_ids, attention_mask=attention_mask)
                if cfg.rdrop_alpha > 0:
                    logits2 = model(input_ids=input_ids, attention_mask=attention_mask)
                    ce_loss = 0.5 * (loss_fn(logits1, labels) + loss_fn(logits2, labels))
                    kl_loss = compute_rdrop_kl(logits1.float(), logits2.float())
                    loss = (ce_loss + cfg.rdrop_alpha * kl_loss) / cfg.grad_accum_steps
                else:
                    loss = loss_fn(logits1, labels) / cfg.grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += loss.item() * cfg.grad_accum_steps

            if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)

            if step % 50 == 0:
                bar.set_postfix(loss=f"{running_loss / step:.4f}")

        if ema is not None:
            ema.apply_shadow(model)
        val_probs = predict_proba(model, val_loader, device, amp_dtype, desc="eval val", use_amp=use_amp)
        val_metrics = defense_score(val_df, val_probs.argmax(1))
        score = val_metrics["Defense Score"]
        print(
            f"  Epoch {epoch}: loss={running_loss / len(train_loader):.4f} | "
            f"Defense={score:.4f} | AvgF1={val_metrics['Average F1']:.4f} | "
            f"USR={val_metrics['USR']:.4f} | "
            f"F1(ba/ro/co)={val_metrics['F1 bangla']:.3f}/"
            f"{val_metrics['F1 romanized']:.3f}/{val_metrics['F1 codemixed']:.3f}"
        )

        if score > best_score:
            best_score = score
            best_metrics = val_metrics
            best_val_probs = val_probs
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
                print(f"  Early stopping triggered at epoch {epoch}.")
                break

    print(f"Finished training {cfg.model_key} in {(time.time() - t0) / 60:.1f} min (best Defense={best_score:.4f})")

    # Load best weights for blind prediction
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    blind_probs = predict_proba(model, blind_loader, device, amp_dtype, desc=f"predict {cfg.phase}", use_amp=use_amp)
    return best_val_probs, blind_probs, best_metrics


def run_training(cfg: TrainConfig) -> None:
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    seed_everything(cfg.seed)

    train_df, dev_df, blind_df = load_datasets(cfg.data_dir, phase=cfg.phase)
    tokenizer = load_tokenizer_safe(cfg.hf_id)

    preds_dir = cfg.output_dir / "preds"
    ckpt_dir = cfg.output_dir / "checkpoints"
    preds_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if cfg.mode == "train_dev":
        val_probs, blind_probs, metrics = train_single_split(
            cfg,
            train_df,
            dev_df,
            blind_df,
            tokenizer,
            ckpt_dir / f"{cfg.model_key}_best.pt",
        )
        np.save(preds_dir / f"{cfg.model_key}_dev.npy", val_probs)
        np.save(preds_dir / f"{cfg.model_key}_blind.npy", blind_probs)
        report = full_evaluation_report(dev_df, val_probs.argmax(1), compute_bootstrap=True)
        with open(preds_dir / f"{cfg.model_key}_metrics.json", "w") as fh:
            json.dump(
                {"metrics": report["metrics"], "bootstrap_ci95": report["bootstrap_ci95"]},
                fh,
                indent=2,
            )
        print(f"Saved dev & blind probabilities for {cfg.model_key} to {preds_dir.resolve()}")

    elif cfg.mode == "cv":
        full_df = pd.concat([train_df, dev_df], ignore_index=True)
        folds = make_stratified_group_folds(full_df, n_splits=cfg.n_folds, seed=cfg.seed)
        oof_probs = np.zeros((len(full_df), 4), dtype=np.float32)
        blind_probs_folds = np.zeros((len(blind_df), 4), dtype=np.float32)

        for fold in range(cfg.n_folds):
            print(f"\n========== {cfg.model_key} | Fold {fold + 1}/{cfg.n_folds} ==========")
            tr_idx = np.where(folds != fold)[0]
            va_idx = np.where(folds == fold)[0]
            val_p, blind_p, _ = train_single_split(
                cfg,
                full_df.iloc[tr_idx].reset_index(drop=True),
                full_df.iloc[va_idx].reset_index(drop=True),
                blind_df,
                tokenizer,
                ckpt_dir / f"{cfg.model_key}_fold{fold}.pt",
            )
            oof_probs[va_idx] = val_p
            blind_probs_folds += blind_p / cfg.n_folds

        report = full_evaluation_report(full_df, oof_probs.argmax(1), compute_bootstrap=True)
        print(
            f"\n[{cfg.model_key} {cfg.n_folds}-Fold OOF] "
            f"Defense={report['metrics']['Defense Score']:.4f} "
            f"(95% CI: {report['bootstrap_ci95']['ci_low']:.4f}-{report['bootstrap_ci95']['ci_high']:.4f})"
        )
        np.save(preds_dir / f"{cfg.model_key}_oof.npy", oof_probs)
        np.save(preds_dir / f"{cfg.model_key}_cv_blind.npy", blind_probs_folds)
        with open(preds_dir / f"{cfg.model_key}_cv_metrics.json", "w") as fh:
            json.dump(
                {"metrics": report["metrics"], "bootstrap_ci95": report["bootstrap_ci95"]},
                fh,
                indent=2,
            )
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Fine-tune a Transformer model for BanglaKnight.")
    parser.add_argument(
        "--model",
        type=str,
        default="muril_base",
        help=f"Registry key ({', '.join(MODEL_REGISTRY.keys())}) or any HuggingFace model ID.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--phase", type=str, default="dev-test", choices=["dev-test", "test"])
    parser.add_argument("--mode", type=str, default="train_dev", choices=["train_dev", "cv"])
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--llrd", type=float, default=0.95)
    parser.add_argument("--pooling", type=str, default="attention", choices=["attention", "mean", "cls"])
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--unsafe-penalty", type=float, default=1.8)
    parser.add_argument("--rdrop-alpha", type=float, default=0.5)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--no-form-prefix", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    reg = MODEL_REGISTRY.get(args.model, {})
    return TrainConfig(
        model_key=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        phase=args.phase,
        mode=args.mode,
        n_folds=args.n_folds,
        max_len=args.max_len or int(reg.get("recommended_max_len", 256)),
        epochs=args.epochs,
        batch_size=args.batch_size or int(reg.get("recommended_batch", 16)),
        grad_accum_steps=args.grad_accum,
        lr=args.lr or float(reg.get("recommended_lr", 2e-5)),
        llrd=args.llrd,
        pooling=args.pooling,
        focal_gamma=args.focal_gamma,
        unsafe_as_safe_penalty=args.unsafe_penalty,
        rdrop_alpha=args.rdrop_alpha,
        use_ema=not args.no_ema,
        use_form_prefix=not args.no_form_prefix,
        seed=args.seed,
    )


if __name__ == "__main__":
    run_training(parse_args())
