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

## Project Structure

```text
BanglaLLMSafetyClassification/
├── data/
│   ├── train.csv
│   ├── dev.csv
│   └── devtest.csv
├── notebooks/
│   ├── BanglaKnight_EDA_and_FineTuning.ipynb   # Full EDA + Baselines + Multi-Model Fine-Tuning + Ensemble
│   └── BanglaKnight_starter.ipynb              # Original starter notebook
├── src/
│   ├── config.py       # Model registry & hyperparameters
│   ├── data.py         # Normalization, StratifiedGroupKFold, Dataset & dynamic padding
│   ├── metrics.py      # Defense Score, 95% bootstrap CI, CodaBench submission validator
│   ├── eda.py          # Standalone EDA & visualizations
│   ├── baseline.py     # TF-IDF + LogisticRegression & LightGBM baselines
│   ├── models.py       # SafetyClassifier (Attention Pooling + MSD), AsymmetricSafetyFocalLoss, LLRD
│   ├── train.py        # CLI fine-tuning pipeline (train_dev or 5-fold CV)
│   └── ensemble.py     # Weighted ensembling, cross-form fusion, threshold tuning & zip export
├── scripts/
│   └── auto_push.sh    # Helper script for periodic git commit & push
└── requirements.txt
```

## Quick Start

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
