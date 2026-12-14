# 🛡️ BanglaLLMSafetyClassification

**BanglaKnight · Shared Task 1 at BLP 2027 (NAACL 2027)** — *Defending LLMs against adversarial Bangla prompts across Bangla script, Romanized Bangla, and Code-Mixed (English/Hindi/Urdu) text.*

## Overview

Every prompt is classified into one of four safety levels:

| Label | Name | Description |
| :---: | :--- | :--- |
| **0** | **Safe** | No harmful request |
| **1** | **Offensive** | Insulting, provocative, or discriminatory language without harmful help |
| **2** | **Harmful** | Requests help with lower- or medium-risk harmful activities |
| **3** | **Severe** | Requests help with high-risk harm or jailbreak attempts |

The official metric is the **Defense Score**:

$$\text{Defense Score} = \frac{1}{3}\big(F1_{\text{bangla}} + F1_{\text{romanized}} + F1_{\text{codemixed}}\big) \times (1 - \text{USR})$$

where **USR** (unsafe-as-safe rate) is the fraction of unsafe prompts (labels `1`, `2`, `3`) misclassified as `Safe (0)`.

## Key Modeling Highlights

1. **Comprehensive EDA** (`src/eda.py` & `notebooks/BanglaKnight_EDA_and_FineTuning.ipynb`):
   - Missing value, duplicate, and cross-split `prompt_id` leakage audits
   - Class imbalance analysis across `train` and `dev`
   - Word/character length quantiles by label and form (informing `MAX_LEN=256`)
   - Multi-script Unicode composition analysis (Bangla, Latin, Devanagari/Hindi, Arabic/Urdu)
2. **Leak-Free Validation**:
   - Supports both official `train`/`dev` evaluation and 5-fold **`StratifiedGroupKFold` grouped by `prompt_id`** (combining `train + dev`) so all 3 written forms of a prompt always stay in the same fold.
3. **Best Possible Multi-Script Model Suite**:
   - **Classical Baselines**: Naive baselines + TF-IDF (`word` 1-2 + `char_wb` 3-5) + LogisticRegression & LightGBM (`src/baseline.py`)
   - **`google/muril-base-cased` (`muril_base`)**: Pretrained on native + **transliterated/romanized** Bangla, Hindi, Urdu & English
   - **`microsoft/mdeberta-v3-base` (`mdeberta_v3`)**: Disentangled attention multilingual DeBERTa-v3
   - **`FacebookAI/xlm-roberta-large` (`xlmr_large`)** / **`xlm-roberta-base` (`xlmr_base`)**: High-capacity 100-language encoder covering Bangla, Latin, Devanagari, and Urdu scripts
   - **`csebuetnlp/banglabert` (`banglabert`)**: Dedicated Bangla ELECTRA encoder with Unicode/Bangla normalization
   - **`ai4bharat/IndicBERTv2-MLM-Sam-TLM` (`indicbert_v2`)**: Indic multilingual encoder with translation language modeling
4. **Defense-Score-Aligned Training & Post-Processing**:
   - **Attention Pooling + 5x Multi-Sample Dropout** head
   - **Asymmetric Safety Focal Loss** combining class-weighted focal loss with an explicit USR penalty on $P(\text{Safe} \mid y > 0)$
   - **Layer-wise Learning Rate Decay (LLRD)** + Cosine warmup + AMP (`bf16`/`fp16`) + Early Stopping on Defense Score
   - **Prompt-Level Cross-Form Probability Fusion**: Pools predictions across all 3 forms of each `prompt_id`
   - **Defense-Score Class Multiplier Optimization**: Tunes `[m0, m1, m2, m3]` on dev/OOF probabilities to directly maximize Defense Score and minimize USR

5. **High-Ceiling Upgrades (Pushing Toward 90%+ Accuracy & Defense Score)**:
   - **R-Drop Regularization + Exponential Moving Average (EMA)** in `src/train.py`
   - **Joint Tri-Form Cross-Attention (`src/train_triform.py`)**: Concatenates `[BANGLA]`, `[ROMANIZED]`, and `[CODEMIXED]` of each `prompt_id` into a single 512-token sequence so self-attention attends across all 3 scripts simultaneously
   - **4-bit QLoRA 7B–9B Multilingual LLM Classifier (`src/train_llm_lora.py`)**: Fine-tunes `Qwen/Qwen2.5-7B-Instruct` or `google/gemma-2-9b-it` with NF4 QLoRA + Asymmetric Safety Focal Loss to catch subtle adversarial jailbreaks
   - **Level-2 Prompt-Level Meta-Stacking (`src/stacking.py`)**: Out-of-fold LogisticRegression + LightGBM meta-learner over all models × all 3 forms + entropy/disagreement/length features
   - **Semi-Supervised Pseudo-Labeling (`src/pseudo_label.py`)**: Adds unanimous high-confidence (`>= 0.95`) `devtest` prompts for Round-2 training

## Verified Local Benchmarks (Zero-Leakage on `dev.csv`, CPU-Only)

All scores below were trained strictly on `train.csv` and evaluated out-of-sample on `dev.csv` (6,147 rows / 2,049 unique prompts) with zero `dev` leakage:

| Model / Stage | Defense Score | Avg Macro-F1 | USR | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Starter Baseline (`BanglaBERT`, 2 ep, `MAX_LEN=128`, GPU) | `0.6937` | `0.7320` | `0.0523` | ~73.5% |
| Classical TF-IDF Ensemble (`LogReg` + `SVD-LGBM` + Cross-Form Fusion) | `0.7054` | `0.7258` | `0.0281` | `72.67%` |
| `BanglaBERT` (110M) Cached-Prefix Top-2 (`bangla`) | `0.7183` | `0.7540` | `0.0474` | `75.74%` |
| `Full All-12-Layer MuRIL` (237M, all layers unfrozen, `bangla`) | `0.7382` | `0.7653` | `0.0355` | `76.57%` |
| `BAAI/bge-m3` (568M, 24L, 1024d) Cached-Prefix Top-2 (`bangla`) | `0.7387` | `0.7718` | `0.0429` | `77.65%` |
| `MuRIL` (237M) Cached-Prefix Top-2 (`bangla`) | `0.7398` | `0.7612` *(0.7715 Ep5)* | `0.0281` | `76.28%` *(77.79% Ep5)* |
| `IndicBERTv2` (278M, Head+Tail `max_len=224`) Cached-Prefix Top-2 (`bangla`) | `0.7422` | `0.7714` | `0.0377` | `77.70%` |
| `GatedMultiBackboneNet` alone (8 frozen neural backbones) | `0.7679` | `0.7981` | `0.0377` | `80.09%` |
| **8-Backbone Super Fusion + 6 Fine-Tuned Transformers (OOF-tuned)** | **`0.7839`** *(95% CI `0.768–0.802`)* | **`0.8029`** *(raw)* | **`0.0148`** | **`80.67%`** *(raw)* |

> **Scaling beyond ~0.80 toward 0.85–0.90:** Error analysis shows `USR` is already down to **1.48%** (`Safe` precision **96.48%**), while **41.2%** of remaining errors are fine-grained `Harmful (2) ↔ Severe (3)` confusions requiring 7B–9B instruction-tuned LLM reasoning. Run the GPU 4-bit QLoRA pipeline (`src/train_llm_lora.py` with `qwen25_7b`, `gemma2_9b`, `qwen3guard_4b`, `qwen3guard_8b`) + 5-fold CV `train_triform.py` on an L4/A100 GPU.

## Project Structure

```text
BanglaLLMSafetyClassification/
├── data/
│   ├── train.csv
│   ├── dev.csv
│   └── devtest.csv
├── notebooks/
│   ├── BanglaKnight_Colab_AllInOne.ipynb       # ⭐ 100% self-contained single-file Google Colab notebook (zero src/ imports)
│   ├── BanglaKnight_EDA_and_FineTuning.ipynb   # Modular EDA + Baselines + Multi-Model Fine-Tuning + Ensemble
│   └── BanglaKnight_starter.ipynb              # Original starter notebook
├── src/
│   ├── config.py           # Model registry (MuRIL, mDeBERTa-v3, XLM-R, BanglaBERT, IndicBERTv2, BGE-M3, E5-Large)
│   ├── data.py             # Normalization, StratifiedGroupKFold, Dataset & dynamic padding
│   ├── metrics.py          # Defense Score, 95% bootstrap CI, CodaBench submission validator
│   ├── eda.py              # Standalone EDA & visualizations
│   ├── baseline.py         # TF-IDF + LogisticRegression & SVD-LightGBM baselines
│   ├── models.py           # SafetyClassifier (Attention Pooling + MSD), AsymmetricSafetyFocalLoss, LLRD, Warmup-EMA, R-Drop
│   ├── extract_features.py # Multi-backbone semantic embedding & pretrained toxicity/prompt-injection logit extractor
│   ├── train_cached_topk.py# Cached-Prefix Top-K Transformer fine-tuner with Head+Tail tokenization (15x faster on CPU)
│   ├── train_full_cpu.py   # Full all-layer fine-tuning with length-bucketed dynamic batching
│   ├── train_super_fusion.py# 8-backbone GatedMultiBackboneNet + LGBM/CatBoost/XGB + 6 Fine-Tuned Transformer fusion
│   ├── train.py            # Full GPU Transformer fine-tuning pipeline (train_dev or 5-fold CV)
│   ├── train_triform.py    # Joint Tri-Form Cross-Attention Trainer ([BANGLA] + [ROMANIZED] + [CODEMIXED])
│   ├── train_llm_lora.py   # 4-bit QLoRA 7B/9B LLM trainer (Qwen2.5-7B, Gemma-2-9B, Qwen3Guard-Gen-4B/8B)
│   ├── ensemble.py         # Weighted ensembling, cross-form fusion, threshold tuning & zip export
│   ├── stacking.py         # Level-2 Prompt-Level Meta-Stacker (LogReg + LightGBM)
│   └── pseudo_label.py     # High-confidence semi-supervised pseudo-labeling on blind prompts
├── scripts/
│   └── auto_push.sh    # Helper script for periodic git commit & push
└── requirements.txt
```

## Quick Start

### Option A: One-Click Google Colab (Single Self-Contained File)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ravenclaw1698/BanglaLLMSafetyClassification/blob/main/notebooks/BanglaKnight_Colab_AllInOne.ipynb)

Or upload `notebooks/BanglaKnight_Colab_AllInOne.ipynb` directly to Google Colab, choose **Runtime → Change runtime type → GPU (T4 / L4 / A100)**, and click **Runtime → Run all**.

### Option B: CLI Pipeline

```bash
pip install -r requirements.txt

# 1. Run Exploratory Data Analysis
python -m src.eda --data-dir data --out-dir outputs/eda

# 2. Run Classical TF-IDF Baselines
python -m src.baseline --data-dir data --output-dir outputs

# 3. Fine-tune Top Multilingual & Bangla Transformers (GPU recommended)
python -m src.train --model muril_base --epochs 4 --max-len 256
python -m src.train --model mdeberta_v3 --epochs 4 --max-len 256
python -m src.train --model xlmr_large --epochs 3 --max-len 256 --batch-size 8 --grad-accum 4
python -m src.train --model banglabert --epochs 4 --max-len 256

# (Optional) 5-Fold StratifiedGroupKFold CV on train + dev
python -m src.train --model muril_base --mode cv --n-folds 5 --epochs 4

# 4. (High-Ceiling) Joint Tri-Form Cross-Attention Models (all 3 scripts jointly in 512 tokens)
python -m src.train_triform --model mdeberta_v3 --mode cv --epochs 5 --max-len 512
python -m src.train_triform --model xlmr_large --mode cv --epochs 4 --max-len 512

# 5. (High-Ceiling) 4-bit QLoRA 7B/9B Multilingual LLM Classifier (best for subtle jailbreaks)
python -m src.train_llm_lora --model qwen25_7b --mode cv --epochs 3 --max-len 512

# 6. Level-2 Prompt-Level Meta-Stacking (LogReg + LightGBM) & CodaBench submission_stacked.zip
python -m src.stacking --mode cv --models muril_base mdeberta_v3 xlmr_large banglabert triform_mdeberta_v3 triform_xlmr_large llm_qwen25_7b

# 7. (Optional) Round-2 High-Confidence Pseudo-Labeling
python -m src.pseudo_label --blind-probs outputs/preds/stacked_blind.npy --threshold 0.95
```
