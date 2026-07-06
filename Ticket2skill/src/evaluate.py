"""
Evaluation metrics for multi-label ticket-to-skill classification.
"""
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    classification_report,
)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    skill_names: List[str],
    device: str = "cuda",
    threshold: float = 0.5,
) -> Dict:
    """
    Evaluate multi-label classification performance.

    Returns dict with: micro_f1, macro_f1, hamming_loss, precision, recall,
                       per_skill metrics.
    """
    model.eval()
    all_preds = []
    all_labels = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].numpy()

        probs = model.predict_proba(input_ids, attention_mask).cpu().numpy()
        preds = (probs >= threshold).astype(np.float32)

        all_preds.append(preds)
        all_labels.append(labels)

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    metrics = {
        "micro_f1": f1_score(all_labels, all_preds, average="micro", zero_division=0),
        "macro_f1": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "hamming_loss": hamming_loss(all_labels, all_preds),
        "precision_micro": precision_score(all_labels, all_preds, average="micro", zero_division=0),
        "recall_micro": recall_score(all_labels, all_preds, average="micro", zero_division=0),
        "precision_macro": precision_score(all_labels, all_preds, average="macro", zero_division=0),
        "recall_macro": recall_score(all_labels, all_preds, average="macro", zero_division=0),
    }

    # Per-skill breakdown
    per_skill = {}
    for i, name in enumerate(skill_names):
        if all_labels[:, i].sum() > 0:
            per_skill[name] = {
                "f1": f1_score(all_labels[:, i], all_preds[:, i], zero_division=0),
                "precision": precision_score(all_labels[:, i], all_preds[:, i], zero_division=0),
                "recall": recall_score(all_labels[:, i], all_preds[:, i], zero_division=0),
                "support": int(all_labels[:, i].sum()),
            }
    metrics["per_skill"] = per_skill

    return metrics


def find_optimal_thresholds(
    model: torch.nn.Module,
    dataloader: DataLoader,
    skill_names: List[str],
    device: str = "cuda",
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Find per-skill optimal thresholds that maximize F1.
    Useful for deployment (don't just use 0.5).

    Returns: {skill_name: optimal_threshold}
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 0.9, 0.05)

    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].numpy()

            probs = model.predict_proba(input_ids, attention_mask).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels)

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    optimal = {}
    for i, name in enumerate(skill_names):
        best_f1 = 0.0
        best_t = 0.5
        for t in thresholds:
            preds = (all_probs[:, i] >= t).astype(np.float32)
            f1 = f1_score(all_labels[:, i], preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)
        optimal[name] = best_t

    return optimal
