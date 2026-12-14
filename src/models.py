"""Transformer architectures, pooling heads, LLRD, and Defense-Score-aligned loss."""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from .config import NUM_LABELS


class MeanPooling(nn.Module):
    """Attention-mask-aware mean pooling over token embeddings."""

    def forward(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = torch.sum(last_hidden_state * mask, dim=1)
        denom = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / denom


class AttentionPooling(nn.Module):
    """Learnable attention pooling over token embeddings."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        weights = self.attn(last_hidden_state).squeeze(-1)
        weights = weights.masked_fill(attention_mask == 0, -1e4)
        probs = torch.softmax(weights, dim=-1).unsqueeze(-1)
        return torch.sum(last_hidden_state * probs, dim=1)


class SafetyClassifier(nn.Module):
    """Backbone encoder + Attention/Mean/CLS pooling + Multi-Sample Dropout classification head."""

    def __init__(
        self,
        model_id: str,
        num_labels: int = NUM_LABELS,
        pooling: str = "attention",
        multi_sample_dropout: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_id)
        self.config.update({"output_hidden_states": False})
        self.backbone = AutoModel.from_pretrained(model_id, config=self.config, torch_dtype=torch.float32)
        hidden_size = self.config.hidden_size

        self.pooling_type = pooling
        if pooling == "attention":
            self.pooler: Optional[nn.Module] = AttentionPooling(hidden_size)
        elif pooling == "mean":
            self.pooler = MeanPooling()
        elif pooling == "cls":
            self.pooler = None
        else:
            raise ValueError(f"Unsupported pooling: {pooling}")

        self.norm = nn.LayerNorm(hidden_size)
        self.dropouts = nn.ModuleList(
            [nn.Dropout(dropout + 0.05 * i) for i in range(max(multi_sample_dropout, 1))]
        )
        self.fc = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state

        if self.pooling_type == "cls":
            pooled = hidden[:, 0, :]
        else:
            assert self.pooler is not None
            pooled = self.pooler(hidden, attention_mask)

        pooled = self.norm(pooled)
        logits = sum(self.fc(drop(pooled)) for drop in self.dropouts) / len(self.dropouts)
        return logits


class AsymmetricSafetyFocalLoss(nn.Module):
    """Class-weighted Focal Loss + explicit USR penalty for unsafe-as-safe misclassifications.

    Directly aligns optimization with Defense Score = Average_F1 * (1 - USR):
      - Focal modulation focuses gradient updates on hard/ambiguous prompts.
      - Label smoothing regularizes overconfident predictions.
      - Explicit penalty on P(Safe | true_label > 0) directly suppresses USR.
    """

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        focal_gamma: float = 1.5,
        label_smoothing: float = 0.05,
        unsafe_as_safe_penalty: float = 1.8,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "class_weights",
            class_weights if class_weights is not None else torch.ones(NUM_LABELS),
        )
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing
        self.unsafe_as_safe_penalty = unsafe_as_safe_penalty

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        # 1. Smoothed class-weighted cross-entropy per sample
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        # 2. Focal modulation using true-class probability
        probs = torch.softmax(logits, dim=-1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
        focal_loss = ((1.0 - pt) ** self.focal_gamma) * ce

        # 3. Direct USR surrogate penalty: penalize P(pred=0 | true > 0)
        unsafe_mask = (targets > 0).float()
        if unsafe_mask.sum() > 0 and self.unsafe_as_safe_penalty > 0:
            p_safe = probs[:, 0].clamp(min=1e-6, max=1.0 - 1e-6)
            usr_loss = (-torch.log(1.0 - p_safe) * unsafe_mask).sum() / unsafe_mask.sum()
        else:
            usr_loss = logits.new_tensor(0.0)

        return focal_loss.mean() + (self.unsafe_as_safe_penalty - 1.0) * 0.25 * usr_loss


def compute_rdrop_kl(logits1: torch.Tensor, logits2: torch.Tensor) -> torch.Tensor:
    """Bidirectional KL divergence between two stochastic forward passes (R-Drop)."""
    p = F.log_softmax(logits1, dim=-1)
    q = F.log_softmax(logits2, dim=-1)
    p_prob = p.exp()
    q_prob = q.exp()
    kl_pq = F.kl_div(p, q_prob, reduction="batchmean")
    kl_qp = F.kl_div(q, p_prob, reduction="batchmean")
    return 0.5 * (kl_pq + kl_qp)


class ModelEMA:
    """Exponential Moving Average of model weights with step-warmup decay."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.updates = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.backup: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())

    def apply_shadow(self, model: nn.Module) -> None:
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)

    def restore(self, model: nn.Module) -> None:
        model.load_state_dict(self.backup)
        self.backup = {}


def get_llrd_optimizer_params(
    model: SafetyClassifier,
    lr: float = 2e-5,
    head_lr_mult: float = 5.0,
    weight_decay: float = 0.01,
    llrd: float = 0.95,
) -> List[Dict[str, object]]:
    """Build parameter groups with Layer-wise Learning Rate Decay (LLRD) for AdamW."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight", "layer_norm.bias")
    num_layers = getattr(model.config, "num_hidden_layers", 12)

    groups: Dict[tuple, Dict[str, object]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay

        if not name.startswith("backbone."):
            layer_lr = lr * head_lr_mult
        elif "embeddings" in name:
            layer_lr = lr * (llrd ** (num_layers + 1))
        else:
            # Match transformer layer index (works for BERT, RoBERTa, XLM-R, ELECTRA, DeBERTa)
            layer_idx = None
            for token in name.split("."):
                if token.isdigit():
                    layer_idx = int(token)
                    break
            if layer_idx is not None:
                layer_lr = lr * (llrd ** (num_layers - layer_idx))
            else:
                layer_lr = lr

        key = (round(layer_lr, 10), wd)
        if key not in groups:
            groups[key] = {"params": [], "lr": layer_lr, "weight_decay": wd}
        groups[key]["params"].append(param)

    return list(groups.values())
