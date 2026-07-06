"""
Steps 2–3: Multi-label classifier head.

Takes embedding z from the encoder and outputs per-skill probabilities.
Uses sigmoid (not softmax) because a ticket can require multiple skills.
"""
import torch
import torch.nn as nn
import numpy as np

from src.config import EncoderConfig, ClassifierConfig
from src.model.encoder import TicketEncoder


class TicketSkillClassifier(nn.Module):
    """
    Full model: Encoder → Classifier Head → skill probabilities.
    """

    def __init__(self, encoder_cfg: EncoderConfig, classifier_cfg: ClassifierConfig):
        super().__init__()
        self.encoder = TicketEncoder(encoder_cfg)
        self.head = nn.Sequential(
            nn.Linear(encoder_cfg.embedding_dim, classifier_cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(classifier_cfg.dropout),
            nn.Linear(classifier_cfg.hidden_dim, classifier_cfg.num_skills),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Returns raw logits (batch, num_skills). Apply sigmoid for probabilities.
        """
        z = self.encoder(input_ids, attention_mask)
        logits = self.head(z)
        return logits

    def predict_proba(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns probabilities in [0,1] per skill."""
        logits = self.forward(input_ids, attention_mask)
        return torch.sigmoid(logits)

    def get_embedding(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Returns the encoder embedding z (useful for analysis)."""
        return self.encoder(input_ids, attention_mask)


def compute_pos_weight(labels: np.ndarray, factor: float = 1.0) -> torch.Tensor:
    """
    Compute per-label pos_weight for BCEWithLogitsLoss.
    pos_weight[i] = num_negative[i] / num_positive[i]
    This rebalances rare skills in the loss.
    """
    num_pos = labels.sum(axis=0)
    num_neg = labels.shape[0] - num_pos
    # avoid division by zero
    num_pos = np.maximum(num_pos, 1.0)
    weights = (num_neg / num_pos) * factor
    return torch.tensor(weights, dtype=torch.float32)
