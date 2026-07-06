"""
Training script: Step 2 (Bootstrapping) and retraining during AL rounds.
"""
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer

from src.config import Config
from src.data.dataset import TicketDataset
from src.model.classifier import TicketSkillClassifier, compute_pos_weight
from src.evaluate import evaluate_model

logger = logging.getLogger(__name__)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(
    model: TicketSkillClassifier,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[object],
    device: str,
    fp16: bool = False,
) -> float:
    """Train for one epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    scaler = torch.amp.GradScaler("cuda") if fp16 and device == "cuda" else None

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        if scaler:
            with torch.amp.autocast("cuda"):
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        if scheduler:
            scheduler.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def train_model(
    model: TicketSkillClassifier,
    labeled_df: pd.DataFrame,
    skill_names: List[str],
    tokenizer: AutoTokenizer,
    config: Config,
    val_df: Optional[pd.DataFrame] = None,
) -> Dict:
    """
    Full training routine (used for bootstrap and AL retraining).

    If val_df is None, splits labeled_df into train/val automatically.
    Returns training metrics dict.
    """
    cfg = config.training
    device = cfg.device if torch.cuda.is_available() else "cpu"

    # Prepare labels array
    labels_array = labeled_df[skill_names].values.astype(np.float32)

    # Build dataset
    full_ds = TicketDataset(
        texts=labeled_df["text"].tolist(),
        labels=labels_array,
        ticket_ids=labeled_df["ticket_id"].tolist(),
        tokenizer=tokenizer,
        max_length=config.encoder.max_seq_length,
    )

    # Train/val split
    if val_df is not None:
        val_labels = val_df[skill_names].values.astype(np.float32)
        val_ds = TicketDataset(
            texts=val_df["text"].tolist(),
            labels=val_labels,
            ticket_ids=val_df["ticket_id"].tolist(),
            tokenizer=tokenizer,
            max_length=config.encoder.max_seq_length,
        )
        train_ds = full_ds
    else:
        val_size = max(1, int(len(full_ds) * cfg.val_split))
        train_size = len(full_ds) - val_size
        train_ds, val_ds = random_split(
            full_ds, [train_size, val_size],
            generator=torch.Generator().manual_seed(cfg.seed),
        )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    # Loss with class rebalancing
    pos_weight = compute_pos_weight(labels_array, factor=cfg.pos_weight_factor).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Optimizer
    model.to(device)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    total_steps = len(train_loader) * cfg.epochs
    scheduler = OneCycleLR(
        optimizer,
        max_lr=cfg.learning_rate,
        total_steps=total_steps,
        pct_start=cfg.warmup_ratio,
    )

    # Training loop
    best_f1 = 0.0
    best_state = None

    for epoch in range(cfg.epochs):
        avg_loss = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, device, cfg.fp16,
        )

        # Validation
        val_metrics = evaluate_model(model, val_loader, skill_names, device)
        macro_f1 = val_metrics["macro_f1"]

        logger.info(
            f"Epoch {epoch+1}/{cfg.epochs} — "
            f"loss: {avg_loss:.4f}, val_macro_F1: {macro_f1:.4f}, "
            f"val_micro_F1: {val_metrics['micro_f1']:.4f}"
        )

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Restore best weights
    if best_state:
        model.load_state_dict(best_state)
        model.to(device)

    return {"best_macro_f1": best_f1, "final_loss": avg_loss}


def save_checkpoint(model: TicketSkillClassifier, path: Path, extra: dict = None):
    """Save model checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    logger.info(f"Checkpoint saved: {path}")


def load_checkpoint(model: TicketSkillClassifier, path: Path, device: str = "cpu"):
    """Load model checkpoint."""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info(f"Checkpoint loaded: {path}")
    return checkpoint
