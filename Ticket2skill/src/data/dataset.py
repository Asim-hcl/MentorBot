"""
PyTorch Dataset for ticket-to-skill multi-label classification.
Handles both labeled (L) and unlabeled (U) pools.
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from src.data.preprocess import clean_ticket_text


class TicketDataset(Dataset):
    """
    Each sample: {input_ids, attention_mask, labels (multi-hot), ticket_id}.
    For unlabeled tickets, labels is a zero vector (ignored in loss).
    """

    def __init__(
        self,
        texts: List[str],
        labels: Optional[np.ndarray],   # shape (n_samples, n_skills) multi-hot
        ticket_ids: Optional[List[str]],
        tokenizer: AutoTokenizer,
        max_length: int = 256,
        clean: bool = True,
    ):
        self.texts = texts
        self.labels = labels
        self.ticket_ids = ticket_ids or [str(i) for i in range(len(texts))]
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.clean = clean

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        if self.clean:
            text = clean_ticket_text(text)

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "ticket_id": self.ticket_ids[idx],
        }

        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)

        return item


# ---------------------------------------------------------------------------
# Helper: load labeled / unlabeled pools from parquet
# ---------------------------------------------------------------------------

def load_pools(
    data_dir: Path,
    skill_names: List[str],
    tokenizer: AutoTokenizer,
    max_length: int = 256,
) -> Tuple[TicketDataset, TicketDataset]:
    """
    Expects two files:
      - data_dir/labeled_pool.parquet   (columns: ticket_id, text, skill_1 .. skill_N)
      - data_dir/unlabeled_pool.parquet (columns: ticket_id, text)
    Returns (labeled_dataset, unlabeled_dataset).
    """
    labeled_path = data_dir / "labeled_pool.parquet"
    unlabeled_path = data_dir / "unlabeled_pool.parquet"

    # Labeled
    df_l = pd.read_parquet(labeled_path)
    labels_l = df_l[skill_names].values.astype(np.float32)
    labeled_ds = TicketDataset(
        texts=df_l["text"].tolist(),
        labels=labels_l,
        ticket_ids=df_l["ticket_id"].tolist(),
        tokenizer=tokenizer,
        max_length=max_length,
    )

    # Unlabeled
    df_u = pd.read_parquet(unlabeled_path)
    unlabeled_ds = TicketDataset(
        texts=df_u["text"].tolist(),
        labels=None,
        ticket_ids=df_u["ticket_id"].tolist(),
        tokenizer=tokenizer,
        max_length=max_length,
    )

    return labeled_ds, unlabeled_ds


def load_skill_names(taxonomy_path: Path) -> List[str]:
    """Load flat list of leaf skill names from the taxonomy JSON."""
    with open(taxonomy_path) as f:
        taxonomy = json.load(f)

    skills = []

    def _walk(node: dict):
        for name, children in node.items():
            if not children:  # leaf
                skills.append(name)
            else:
                _walk(children)

    _walk(taxonomy)
    return skills
