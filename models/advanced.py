"""Transformer models (PyTorch + HuggingFace).

Two approaches are compared, as the brief asks:

**Pipeline** (two separately trained models)
    1. :class:`EmotionClassifier` predicts the emotion of every utterance.
    2. :class:`CauseClassifier` takes (predicted emotion + target, candidate +
       context) and decides whether the candidate caused the emotion.
    Errors of step 1 propagate to step 2.

**Joint** (one multi-task model)
    :class:`JointEmotionCauseModel` shares one encoder and has two heads: the
    emotion of the target and whether the candidate is a cause. Both losses
    are trained together (``loss = loss_cause + lambda * loss_emotion``), so
    the encoder learns representations useful for both tasks. The emotion is
    NOT given as input, which removes error propagation.

All models read the first token (``<s>`` / ``[CLS]``) representation.
"""

from __future__ import annotations

from typing import Dict, Optional, Union

import torch
from torch import nn
from transformers import AutoModel, PreTrainedModel

from src.preprocessing import EMOTIONS


def _load_encoder(encoder: Union[str, PreTrainedModel]) -> PreTrainedModel:
    """Accept a HuggingFace model name or an already-built encoder (for tests)."""
    return AutoModel.from_pretrained(encoder) if isinstance(encoder, str) else encoder


class _EncoderWithHeads(nn.Module):
    """Shared code: encoder -> first-token vector -> dropout."""

    def __init__(self, encoder: Union[str, PreTrainedModel], dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = _load_encoder(encoder)
        self.hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return the ``(batch, hidden)`` first-token representation."""
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.dropout(out.last_hidden_state[:, 0])


class EmotionClassifier(_EncoderWithHeads):
    """Utterance (+ context) -> one of 7 emotions."""

    def __init__(self, encoder: Union[str, PreTrainedModel], dropout: float = 0.1) -> None:
        super().__init__(encoder, dropout)
        self.head = nn.Linear(self.hidden, len(EMOTIONS))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                **_: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"emotion_logits": self.head(self.encode(input_ids, attention_mask))}


class CauseClassifier(_EncoderWithHeads):
    """(Target, candidate) pair -> cause / not cause."""

    def __init__(self, encoder: Union[str, PreTrainedModel], dropout: float = 0.1) -> None:
        super().__init__(encoder, dropout)
        self.head = nn.Linear(self.hidden, 2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                **_: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {"cause_logits": self.head(self.encode(input_ids, attention_mask))}


class JointEmotionCauseModel(_EncoderWithHeads):
    """Shared encoder with an emotion head and a cause head."""

    def __init__(self, encoder: Union[str, PreTrainedModel], dropout: float = 0.1) -> None:
        super().__init__(encoder, dropout)
        self.emotion_head = nn.Linear(self.hidden, len(EMOTIONS))
        self.cause_head = nn.Linear(self.hidden, 2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                **_: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.encode(input_ids, attention_mask)
        return {"emotion_logits": self.emotion_head(h), "cause_logits": self.cause_head(h)}


def compute_loss(outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor],
                 emotion_weight: float = 1.0,
                 cause_class_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Sum the losses of whichever heads the model has.

    ``emotion_weight`` is the lambda of the joint model (lambda=0 is the
    "no emotion supervision" ablation). ``cause_class_weight`` re-weights the
    rare positive class.
    """
    loss = torch.zeros((), device=next(iter(outputs.values())).device)
    if "cause_logits" in outputs and "cause_label" in batch:
        loss = loss + nn.functional.cross_entropy(outputs["cause_logits"], batch["cause_label"],
                                                  weight=cause_class_weight)
    if "emotion_logits" in outputs and "emotion_label" in batch and emotion_weight > 0:
        loss = loss + emotion_weight * nn.functional.cross_entropy(
            outputs["emotion_logits"], batch["emotion_label"])
    return loss


MODEL_CLASSES = {
    "emotion": EmotionClassifier,
    "cause": CauseClassifier,
    "joint": JointEmotionCauseModel,
}
