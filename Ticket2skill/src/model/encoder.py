"""
Step 1: Embedding Vectorization
z = Encoder(T)

Wraps a pretrained transformer to produce fixed-length embeddings
from the [CLS] token.
"""
import torch
import torch.nn as nn
from transformers import AutoModel

from src.config import EncoderConfig


class TicketEncoder(nn.Module):
    """
    Produces a dense embedding z for each ticket text.
    Uses the [CLS] token output from a pretrained transformer.
    """

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone = AutoModel.from_pretrained(cfg.model_name)
        self.dropout = nn.Dropout(cfg.dropout)

        # Freeze first N layers to save memory / speed up training
        if cfg.freeze_layers > 0:
            modules = [self.backbone.embeddings] + list(self.backbone.encoder.layer[:cfg.freeze_layers])
            for module in modules:
                for param in module.parameters():
                    param.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            input_ids:      (batch, seq_len)
            attention_mask:  (batch, seq_len)
        Returns:
            z: (batch, embedding_dim)  — the [CLS] embedding
        """
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        z = self.dropout(cls_embedding)
        return z

    @property
    def embedding_dim(self) -> int:
        return self.cfg.embedding_dim
