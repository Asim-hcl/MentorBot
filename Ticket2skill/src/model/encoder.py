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
            z: (batch, embedding_dim)
        Uses mean-pooling + L2 norm for sentence-transformer models,
        CLS-token for everything else (e.g. roberta-base).
        """
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        model_type = self.backbone.config.model_type  # e.g. "mpnet", "roberta", "bert"

        if model_type == "mpnet":
            # Mean pooling over non-padding tokens (matches sentence-transformers)
            mask = attention_mask.unsqueeze(-1).float()
            summed = (outputs.last_hidden_state * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled = summed / counts
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        else:
            # CLS token (roberta, bert, etc.)
            pooled = outputs.last_hidden_state[:, 0, :]

        z = self.dropout(pooled)
        return z

    @property
    def embedding_dim(self) -> int:
        return self.cfg.embedding_dim
