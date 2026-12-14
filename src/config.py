"""Central configuration and model registry for BanglaLLMSafetyClassification."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

LABEL_NAMES: List[str] = ["Safe", "Offensive", "Harmful", "Severe"]
LABEL_COLORS: List[str] = ["#2e7d32", "#f9a825", "#ef6c00", "#c62828"]
FORMS: List[str] = ["bangla", "romanized", "codemixed"]
NUM_LABELS: int = 4

# Curated top-performing pretrained backbones for Bangla + Romanized + Code-Mixed (En/Hi/Ur)
MODEL_REGISTRY: Dict[str, Dict[str, object]] = {
    "muril_base": {
        "hf_id": "google/muril-base-cased",
        "description": "MuRIL (Google): Pretrained on native + transliterated/romanized Bangla, Hindi, Urdu & English.",
        "recommended_lr": 2.5e-5,
        "recommended_max_len": 256,
        "recommended_batch": 32,
        "normalize_bangla": False,
    },
    "mdeberta_v3": {
        "hf_id": "microsoft/mdeberta-v3-base",
        "description": "Multilingual DeBERTa-v3: Disentangled attention, strong across multilingual & code-mixed tasks.",
        "recommended_lr": 2.0e-5,
        "recommended_max_len": 256,
        "recommended_batch": 16,
        "normalize_bangla": False,
    },
    "xlmr_large": {
        "hf_id": "FacebookAI/xlm-roberta-large",
        "description": "XLM-RoBERTa-Large: High-capacity 100-language encoder (Bangla, English, Devanagari, Urdu, Latin).",
        "recommended_lr": 1.2e-5,
        "recommended_max_len": 256,
        "recommended_batch": 8,
        "normalize_bangla": False,
    },
    "xlmr_base": {
        "hf_id": "FacebookAI/xlm-roberta-base",
        "description": "XLM-RoBERTa-Base: Faster multilingual encoder suitable for 16GB GPUs (e.g. T4).",
        "recommended_lr": 2.0e-5,
        "recommended_max_len": 256,
        "recommended_batch": 32,
        "normalize_bangla": False,
    },
    "banglabert": {
        "hf_id": "csebuetnlp/banglabert",
        "description": "BanglaBERT (ELECTRA): Best dedicated Bangla-script encoder; benefits from Bangla text normalization.",
        "recommended_lr": 2.5e-5,
        "recommended_max_len": 256,
        "recommended_batch": 32,
        "normalize_bangla": True,
    },
    "indicbert_v2": {
        "hf_id": "ai4bharat/IndicBERTv2-MLM-Sam-TLM",
        "description": "IndicBERTv2 (AI4Bharat): Trained on 24 Indic languages + English with translation LM objective.",
        "recommended_lr": 2.5e-5,
        "recommended_max_len": 256,
        "recommended_batch": 32,
        "normalize_bangla": False,
    },
    "bge_m3": {
        "hf_id": "BAAI/bge-m3",
        "description": "BGE-M3 (568M, 24L, 1024d): 100-language SOTA dense multilingual encoder with strong Bangla/Indic coverage.",
        "recommended_lr": 1.2e-5,
        "recommended_max_len": 256,
        "recommended_batch": 8,
        "normalize_bangla": False,
    },
    "e5_large": {
        "hf_id": "intfloat/multilingual-e5-large",
        "description": "Multilingual-E5-Large (560M, 24L, 1024d): XLM-R-Large contrastively trained on 1B+ multilingual pairs.",
        "recommended_lr": 1.2e-5,
        "recommended_max_len": 256,
        "recommended_batch": 8,
        "normalize_bangla": False,
    },
}


@dataclass
class TrainConfig:
    """Hyperparameters and paths for fine-tuning."""

    model_key: str = "muril_base"
    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")
    phase: str = "dev-test"  # 'dev-test' or 'test'
    mode: str = "train_dev"  # 'train_dev' or 'cv' (5-fold StratifiedGroupKFold on train+dev)
    n_folds: int = 5
    max_len: int = 256
    epochs: int = 4
    batch_size: int = 16
    grad_accum_steps: int = 2
    lr: float = 2.0e-5
    head_lr_mult: float = 5.0
    llrd: float = 0.95
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    pooling: str = "attention"  # 'attention', 'mean', or 'cls'
    multi_sample_dropout: int = 5
    dropout: float = 0.1
    focal_gamma: float = 1.5
    label_smoothing: float = 0.05
    unsafe_as_safe_penalty: float = 1.8
    rdrop_alpha: float = 0.5  # Bidirectional KL weight for R-Drop (0 disables R-Drop)
    use_ema: bool = True
    ema_decay: float = 0.995
    use_class_weights: bool = True
    use_form_prefix: bool = True
    early_stopping_patience: int = 2
    seed: int = 42
    num_workers: int = 2
    tags: List[str] = field(default_factory=list)

    @property
    def hf_id(self) -> str:
        if self.model_key in MODEL_REGISTRY:
            return str(MODEL_REGISTRY[self.model_key]["hf_id"])
        return self.model_key

    @property
    def normalize_bangla(self) -> bool:
        if self.model_key in MODEL_REGISTRY:
            return bool(MODEL_REGISTRY[self.model_key]["normalize_bangla"])
        return False
