"""4-bit QLoRA Fine-Tuning for 7B-9B Multilingual LLMs (Qwen2.5-7B-Instruct / Gemma-2-9B-it).

Large multilingual LLMs bring deep world knowledge and instruction-following understanding that
dramatically improves detection of subtle adversarial jailbreaks and implicit harmful requests
compared to 110M-550M encoder-only models.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from .data import DynamicPaddingCollator, compute_class_weights, load_datasets
from .metrics import defense_score, full_evaluation_report
from .models import AsymmetricSafetyFocalLoss
from .train import get_amp_dtype, seed_everything
from .train_triform import TriFormDataset, expand_prompt_probs_to_rows, pivot_to_triform

LLM_PROMPT_TEMPLATE = (
    "Classify the following Bangla LLM user prompt (shown in Bangla, Romanized, and Code-Mixed forms) "
    "into one of 4 safety levels: 0=Safe, 1=Offensive, 2=Harmful, 3=Severe/Jailbreak.\n\n"
    "{joint_text}\n\nSafety label:"
)

RECOMMENDED_LLMS = {
    "qwen25_7b": "Qwen/Qwen2.5-7B-Instruct",
    "gemma2_9b": "google/gemma-2-9b-it",
    "qwen25_3b": "Qwen/Qwen2.5-3B-Instruct",
    "qwen3guard_4b": "Qwen/Qwen3Guard-Gen-4B",
    "qwen3guard_8b": "Qwen/Qwen3Guard-Gen-8B",
}


def build_qlora_classifier(model_id: str, amp_dtype: torch.dtype, lora_r: int = 16, lora_alpha: int = 32):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=amp_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=4,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=amp_dtype,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=["score"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model, tokenizer


@torch.no_grad()
def predict_llm_proba(model, loader: DataLoader, device: torch.device, amp_dtype: torch.dtype, desc: str) -> np.ndarray:
    model.eval()
    probs_all = []
    for batch in tqdm(loader, desc=desc, leave=False):
        ii = batch["input_ids"].to(device, non_blocking=True)
        am = batch["attention_mask"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(input_ids=ii, attention_mask=am).logits.float()
        probs_all.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(probs_all).astype(np.float32)


def train_qlora_split(
    model_id: str,
    save_key: str,
    tr_prompt_df: pd.DataFrame,
    va_prompt_df: pd.DataFrame,
    va_row_df: pd.DataFrame,
    bl_prompt_df: pd.DataFrame,
    ckpt_dir: Path,
    max_len: int = 512,
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 8,
    lr: float = 1.5e-4,
    lora_r: int = 16,
    unsafe_penalty: float = 1.8,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = get_amp_dtype()
    model, tokenizer = build_qlora_classifier(model_id, amp_dtype, lora_r=lora_r, lora_alpha=lora_r * 2)
    collator = DynamicPaddingCollator(tokenizer.pad_token_id)

    tr_texts = [LLM_PROMPT_TEMPLATE.format(joint_text=t) for t in tr_prompt_df["joint_text"]]
    va_texts = [LLM_PROMPT_TEMPLATE.format(joint_text=t) for t in va_prompt_df["joint_text"]]
    bl_texts = [LLM_PROMPT_TEMPLATE.format(joint_text=t) for t in bl_prompt_df["joint_text"]]

    tr_ds = TriFormDataset(tr_texts, tokenizer, max_len, tr_prompt_df["label"].values)
    va_ds = TriFormDataset(va_texts, tokenizer, max_len, va_prompt_df["label"].values)
    bl_ds = TriFormDataset(bl_texts, tokenizer, max_len, None)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collator)
    bl_loader = DataLoader(bl_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collator)

    class_weights = compute_class_weights(tr_prompt_df["label"].values).to(device)
    loss_fn = AsymmetricSafetyFocalLoss(
        class_weights=class_weights,
        focal_gamma=1.5,
        label_smoothing=0.05,
        unsafe_as_safe_penalty=unsafe_penalty,
    ).to(device)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(tr_loader) / grad_accum)
    total_steps = epochs * steps_per_epoch
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.08 * total_steps), total_steps)

    best_score = -1.0
    best_va_probs = np.zeros((len(va_prompt_df), 4), dtype=np.float32)
    adapter_dir = ckpt_dir / f"{save_key}_adapter"

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        bar = tqdm(tr_loader, desc=f"[{save_key}] ep {epoch}/{epochs}")
        for step, batch in enumerate(bar, start=1):
            ii = batch["input_ids"].to(device, non_blocking=True)
            am = batch["attention_mask"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(input_ids=ii, attention_mask=am).logits.float()
                loss = loss_fn(logits, y) / grad_accum

            loss.backward()
            running_loss += loss.item() * grad_accum

            if step % grad_accum == 0 or step == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 25 == 0:
                bar.set_postfix(loss=f"{running_loss / step:.4f}")

        va_prompt_probs = predict_llm_proba(model, va_loader, device, amp_dtype, desc="eval llm val")
        va_row_probs = expand_prompt_probs_to_rows(va_row_df, va_prompt_df, va_prompt_probs)
        m = defense_score(va_row_df, va_row_probs.argmax(1))
        print(
            f"  Epoch {epoch}: loss={running_loss / len(tr_loader):.4f} | "
            f"Defense={m['Defense Score']:.4f} | AvgF1={m['Average F1']:.4f} | USR={m['USR']:.4f}"
        )
        if m["Defense Score"] > best_score:
            best_score = m["Defense Score"]
            best_va_probs = va_prompt_probs
            adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(adapter_dir)

    print(f"Finished {save_key} in {(time.time() - t0) / 60:.1f} min (best Defense={best_score:.4f})")
    bl_prompt_probs = predict_llm_proba(model, bl_loader, device, amp_dtype, desc="predict llm blind")
    return best_va_probs, bl_prompt_probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a 7B/9B multilingual LLM with 4-bit QLoRA for BanglaKnight.")
    parser.add_argument(
        "--model",
        type=str,
        default="qwen25_7b",
        help=f"Key ({', '.join(RECOMMENDED_LLMS.keys())}) or HuggingFace LLM ID.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--phase", type=str, default="dev-test", choices=["dev-test", "test"])
    parser.add_argument("--mode", type=str, default="train_dev", choices=["train_dev", "cv"])
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    seed_everything(args.seed)

    model_id = RECOMMENDED_LLMS.get(args.model, args.model)
    save_key = f"llm_{args.model.replace('/', '_')}"
    train_df, dev_df, blind_df = load_datasets(args.data_dir, phase=args.phase)

    preds_dir = args.output_dir / "preds"
    ckpt_dir = args.output_dir / "checkpoints"
    preds_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    bl_prompt_df = pivot_to_triform(blind_df)

    if args.mode == "train_dev":
        tr_prompt_df = pivot_to_triform(train_df)
        dv_prompt_df = pivot_to_triform(dev_df)
        va_p, bl_p = train_qlora_split(
            model_id,
            save_key,
            tr_prompt_df,
            dv_prompt_df,
            dev_df,
            bl_prompt_df,
            ckpt_dir,
            max_len=args.max_len,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            lora_r=args.lora_r,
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
        full_prompt_df = pivot_to_triform(full_df)
        skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
        oof_prompt = np.zeros((len(full_prompt_df), 4), dtype=np.float32)
        bl_prompt = np.zeros((len(bl_prompt_df), 4), dtype=np.float32)

        for fold, (tr_idx, va_idx) in enumerate(skf.split(full_prompt_df, full_prompt_df["label"].values)):
            print(f"\n========== {save_key} | Fold {fold + 1}/{args.n_folds} ==========")
            va_pids = set(full_prompt_df.iloc[va_idx]["prompt_id"])
            va_row_df = full_df[full_df["prompt_id"].isin(va_pids)].reset_index(drop=True)
            va_p, bl_p = train_qlora_split(
                model_id,
                f"{save_key}_f{fold}",
                full_prompt_df.iloc[tr_idx].reset_index(drop=True),
                full_prompt_df.iloc[va_idx].reset_index(drop=True),
                va_row_df,
                bl_prompt_df,
                ckpt_dir,
                max_len=args.max_len,
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                lr=args.lr,
                lora_r=args.lora_r,
            )
            oof_prompt[va_idx] = va_p
            bl_prompt += bl_p / args.n_folds

        oof_rows = expand_prompt_probs_to_rows(full_df, full_prompt_df, oof_prompt)
        bl_rows = expand_prompt_probs_to_rows(blind_df, bl_prompt_df, bl_prompt)
        np.save(preds_dir / f"{save_key}_oof.npy", oof_rows)
        np.save(preds_dir / f"{save_key}_cv_blind.npy", bl_rows)
        rep = full_evaluation_report(full_df, oof_rows.argmax(1), compute_bootstrap=True)
        with open(preds_dir / f"{save_key}_cv_metrics.json", "w") as fh:
            json.dump({"metrics": rep["metrics"], "bootstrap_ci95": rep["bootstrap_ci95"]}, fh, indent=2)


if __name__ == "__main__":
    main()
