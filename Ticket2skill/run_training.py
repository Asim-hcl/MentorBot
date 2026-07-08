"""
run_training.py — End-to-end training pipeline for Ticket-to-Skill model.

Usage:
    python run_training.py                           # full training
    python run_training.py --epochs 5 --batch_size 8 # override defaults
    python run_training.py --cpu                     # force CPU

Outputs (saved to outputs/):
    - training_curves.png      (loss + F1 per epoch)
    - per_skill_f1.png         (bar chart of per-skill F1)
    - confusion_heatmap.png    (prediction heatmap)
    - best_model.pt            (model checkpoint)
    - training_report.json     (all metrics)
"""
import argparse
import json
import logging
import os
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, hamming_loss, precision_score, recall_score

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Resolve project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------

SKILL_NAMES = [
    "python", "javascript", "java", "sql",
    "devops_cicd", "docker_kubernetes", "aws_cloud",
    "machine_learning", "data_engineering",
    "react_frontend", "nodejs_backend",
    "security", "networking",
    "database_admin", "api_development",
    "qa_testing", "linux_sysadmin", "microservices",
]
NUM_SKILLS = len(SKILL_NAMES)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(PROJECT_ROOT / "data" / "raw" / "ticket_skill_mapping_1100.xlsx"))
    p.add_argument("--output_dir", default=str(PROJECT_ROOT / "outputs"))
    p.add_argument("--checkpoint_dir", default=str(PROJECT_ROOT / "checkpoints"))
    p.add_argument("--model_name", default="sentence-transformers/all-mpnet-base-v2",
                   help="Sentence-Transformer model from HF (e.g. all-mpnet-base-v2, all-MiniLM-L6-v2).")
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--freeze_layers", type=int, default=0,
                   help="Number of early transformer layers to freeze (0 = fine-tune everything).")
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 2. Data loading & preprocessing
# ---------------------------------------------------------------------------

def load_and_prepare_data(xlsx_path: str, seed: int = 42):
    """Load the xlsx, build multi-hot labels, split into train/val/test."""
    df = pd.read_excel(xlsx_path, header=1)
    logger.info(f"Loaded {len(df)} rows from {xlsx_path}")

    # Use only labeled rows
    df = df.dropna(subset=["verified_skills"]).reset_index(drop=True)
    logger.info(f"Labeled rows: {len(df)}")

    # Build text input: prefer new_ticket_text, fallback to title + description
    if "new_ticket_text" in df.columns:
        df["text"] = df["new_ticket_text"].fillna(
            df["title"].fillna("") + " " + df["description"].fillna("")
        )
    else:
        df["text"] = df["title"].fillna("") + " " + df["description"].fillna("")

    # Build multi-hot labels
    label_matrix = np.zeros((len(df), NUM_SKILLS), dtype=np.float32)
    for i, skills_str in enumerate(df["verified_skills"]):
        for skill in str(skills_str).split("|"):
            skill = skill.strip()
            if skill in SKILL_NAMES:
                label_matrix[i, SKILL_NAMES.index(skill)] = 1.0

    # Stratified split using the most common skill as stratify key
    primary_label = label_matrix.argmax(axis=1)
    train_idx, temp_idx = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=seed, stratify=primary_label
    )
    # Split temp into val/test
    temp_primary = primary_label[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, random_state=seed, stratify=temp_primary
    )

    splits = {
        "train": (df.iloc[train_idx]["text"].tolist(), label_matrix[train_idx]),
        "val":   (df.iloc[val_idx]["text"].tolist(),   label_matrix[val_idx]),
        "test":  (df.iloc[test_idx]["text"].tolist(),  label_matrix[test_idx]),
    }

    logger.info(f"Split sizes — train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}")

    # Label distribution
    train_label_counts = label_matrix[train_idx].sum(axis=0)
    logger.info("Train label counts:")
    for name, count in zip(SKILL_NAMES, train_label_counts):
        logger.info(f"  {name:25s} {int(count):4d}")

    return splits, label_matrix[train_idx]


# ---------------------------------------------------------------------------
# 3. PyTorch Dataset
# ---------------------------------------------------------------------------

class TicketDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float32),
        }
        return item


# ---------------------------------------------------------------------------
# 4. Model
# ---------------------------------------------------------------------------

class TicketSkillModel(nn.Module):
    """Sentence-Transformer encoder + multi-label classifier head.

    Uses mean pooling over token embeddings (masked by attention_mask), matching
    how sentence-transformers builds sentence representations. Embedding is
    L2-normalized before the classifier head.
    """

    def __init__(self, model_name, num_skills, hidden_dim=256, dropout=0.3, freeze_layers=0):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(model_name)

        # Optionally freeze early layers of the transformer
        if freeze_layers > 0 and hasattr(self.encoder, "encoder") and hasattr(self.encoder, "embeddings"):
            modules = [self.encoder.embeddings] + list(self.encoder.encoder.layer[:freeze_layers])
            for m in modules:
                for p in m.parameters():
                    p.requires_grad = False

        emb_dim = self.encoder.config.hidden_size  # 768 for mpnet-base, 384 for MiniLM-L6
        self.head = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_skills),
        )

    @staticmethod
    def mean_pool(last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).float()
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        return summed / counts

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.mean_pool(out.last_hidden_state, attention_mask)
        pooled = nn.functional.normalize(pooled, p=2, dim=1)
        return self.head(pooled)

    def predict_proba(self, input_ids, attention_mask):
        return torch.sigmoid(self.forward(input_ids, attention_mask))


# ---------------------------------------------------------------------------
# 5. Training & evaluation
# ---------------------------------------------------------------------------

def compute_metrics(all_labels, all_probs, threshold=0.5):
    preds = (all_probs >= threshold).astype(np.float32)
    return {
        "micro_f1": f1_score(all_labels, preds, average="micro", zero_division=0),
        "macro_f1": f1_score(all_labels, preds, average="macro", zero_division=0),
        "hamming_loss": hamming_loss(all_labels, preds),
        "precision_micro": precision_score(all_labels, preds, average="micro", zero_division=0),
        "recall_micro": recall_score(all_labels, preds, average="micro", zero_division=0),
    }


def compute_per_skill_f1(all_labels, all_probs, threshold=0.5):
    preds = (all_probs >= threshold).astype(np.float32)
    result = {}
    for i, name in enumerate(SKILL_NAMES):
        result[name] = f1_score(all_labels[:, i], preds[:, i], zero_division=0)
    return result


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        probs = model.predict_proba(ids, mask).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(batch["labels"].numpy())
    return np.concatenate(all_labels), np.concatenate(all_probs)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, fp16=False):
    model.train()
    total_loss = 0
    scaler = torch.amp.GradScaler("cuda") if fp16 else None

    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        optimizer.zero_grad()

        if scaler:
            with torch.amp.autocast("cuda"):
                logits = model(ids, mask)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(ids, mask)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if scheduler:
            scheduler.step()
        total_loss += loss.item()

    return total_loss / len(loader)


# ---------------------------------------------------------------------------
# 6. Plotting
# ---------------------------------------------------------------------------

def save_training_curves(history, output_dir):
    """Save loss and F1 curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss curve
    axes[0].plot(epochs, history["train_loss"], "o-", label="Train Loss", color="#2563eb")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # F1 curves
    axes[1].plot(epochs, history["val_micro_f1"], "s-", label="Micro-F1", color="#16a34a")
    axes[1].plot(epochs, history["val_macro_f1"], "^-", label="Macro-F1", color="#dc2626")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1 Score")
    axes[1].set_title("Validation F1 Scores")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0, 1)

    # Hamming loss
    axes[2].plot(epochs, history["val_hamming"], "D-", label="Hamming Loss", color="#9333ea")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Hamming Loss")
    axes[2].set_title("Validation Hamming Loss")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {path}")


def save_per_skill_f1_chart(per_skill_f1, output_dir):
    """Horizontal bar chart of per-skill F1."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(per_skill_f1.keys())
    scores = list(per_skill_f1.values())
    # Sort by score
    sorted_pairs = sorted(zip(names, scores), key=lambda x: x[1])
    names, scores = zip(*sorted_pairs)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#dc2626" if s < 0.5 else "#f59e0b" if s < 0.7 else "#16a34a" for s in scores]
    bars = ax.barh(names, scores, color=colors, edgecolor="white", height=0.7)

    # Add value labels
    for bar, score in zip(bars, scores):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{score:.2f}", va="center", fontsize=9)

    ax.set_xlim(0, 1.1)
    ax.set_xlabel("F1 Score")
    ax.set_title("Per-Skill F1 Score (Test Set)")
    ax.axvline(x=0.5, color="#dc2626", linestyle="--", alpha=0.4, label="F1 = 0.5")
    ax.axvline(x=0.7, color="#f59e0b", linestyle="--", alpha=0.4, label="F1 = 0.7")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "per_skill_f1.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {path}")


def save_prediction_heatmap(labels, probs, output_dir, n_samples=50):
    """Heatmap: predicted probs vs ground truth for a sample of test tickets."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(n_samples, len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(20, max(8, n * 0.25)))

    for ax, data, title in [
        (axes[0], labels[:n], "Ground Truth"),
        (axes[1], probs[:n], "Predicted Probabilities"),
    ]:
        im = ax.imshow(data, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
        ax.set_xticks(range(NUM_SKILLS))
        ax.set_xticklabels(SKILL_NAMES, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("Ticket #")
        ax.set_title(title)

    plt.colorbar(im, ax=axes, shrink=0.6, label="Score")
    plt.tight_layout()
    path = os.path.join(output_dir, "prediction_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {path}")


# ---------------------------------------------------------------------------
# 7. Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    fp16 = device == "cuda"
    logger.info(f"Device: {device}, FP16: {fp16}")

    # --- Data ---
    splits, train_labels = load_and_prepare_data(args.data, args.seed)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    train_ds = TicketDataset(splits["train"][0], splits["train"][1], tokenizer, args.max_len)
    val_ds   = TicketDataset(splits["val"][0],   splits["val"][1],   tokenizer, args.max_len)
    test_ds  = TicketDataset(splits["test"][0],  splits["test"][1],  tokenizer, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size)

    # --- Model ---
    model = TicketSkillModel(
        model_name=args.model_name,
        num_skills=NUM_SKILLS,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        freeze_layers=args.freeze_layers,
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"Parameters: {total:,} total, {trainable:,} trainable ({100*trainable/total:.1f}%)")

    # Class-weighted loss
    num_pos = train_labels.sum(axis=0)
    num_neg = train_labels.shape[0] - num_pos
    pos_weight = torch.tensor(np.maximum(num_neg / np.maximum(num_pos, 1), 1.0), dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Optimizer + scheduler
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=0.01,
    )
    total_steps = len(train_loader) * args.epochs
    scheduler = OneCycleLR(optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)

    # --- Training ---
    history = {
        "train_loss": [], "val_micro_f1": [], "val_macro_f1": [], "val_hamming": [],
    }
    best_f1 = 0.0
    best_state = None

    logger.info(f"\n{'='*60}")
    logger.info(f"Starting training: {args.epochs} epochs, batch_size={args.batch_size}")
    logger.info(f"{'='*60}")

    best_ckpt_path = os.path.join(args.checkpoint_dir, "best_model.pt")
    latest_ckpt_path = os.path.join(args.checkpoint_dir, "latest.pt")

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device, fp16)
        val_labels, val_probs = evaluate(model, val_loader, device)
        metrics = compute_metrics(val_labels, val_probs)

        history["train_loss"].append(loss)
        history["val_micro_f1"].append(metrics["micro_f1"])
        history["val_macro_f1"].append(metrics["macro_f1"])
        history["val_hamming"].append(metrics["hamming_loss"])

        # Always save the latest checkpoint (for resume / inspection)
        torch.save({
            "epoch": epoch,
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "skill_names": SKILL_NAMES,
            "args": vars(args),
            "val_metrics": metrics,
        }, latest_ckpt_path)

        marker = ""
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            # Persist best model immediately so we don't lose it on crash
            torch.save({
                "epoch": epoch,
                "model_state_dict": best_state,
                "skill_names": SKILL_NAMES,
                "args": vars(args),
                "val_metrics": metrics,
            }, best_ckpt_path)
            marker = f" ★ best (saved to {best_ckpt_path})"

        logger.info(
            f"Epoch {epoch:2d}/{args.epochs} │ "
            f"loss: {loss:.4f} │ "
            f"micro-F1: {metrics['micro_f1']:.4f} │ "
            f"macro-F1: {metrics['macro_f1']:.4f} │ "
            f"hamming: {metrics['hamming_loss']:.4f}"
            f"{marker}"
        )

    # Restore best model
    if best_state:
        model.load_state_dict(best_state)
        model.to(device)

    # --- Test evaluation ---
    logger.info(f"\n{'='*60}")
    logger.info("Evaluating on test set...")
    test_labels, test_probs = evaluate(model, test_loader, device)
    test_metrics = compute_metrics(test_labels, test_probs)
    per_skill = compute_per_skill_f1(test_labels, test_probs)

    logger.info(f"TEST micro-F1:  {test_metrics['micro_f1']:.4f}")
    logger.info(f"TEST macro-F1:  {test_metrics['macro_f1']:.4f}")
    logger.info(f"TEST hamming:   {test_metrics['hamming_loss']:.4f}")
    logger.info(f"TEST precision: {test_metrics['precision_micro']:.4f}")
    logger.info(f"TEST recall:    {test_metrics['recall_micro']:.4f}")

    # --- Save outputs ---
    # Plots
    save_training_curves(history, args.output_dir)
    save_per_skill_f1_chart(per_skill, args.output_dir)
    save_prediction_heatmap(test_labels, test_probs, args.output_dir)

    # Final best checkpoint (re-save with test metrics + history included)
    ckpt_path = os.path.join(args.checkpoint_dir, "best_model.pt")
    torch.save({
        "model_state_dict": best_state or {k: v.cpu() for k, v in model.state_dict().items()},
        "skill_names": SKILL_NAMES,
        "args": vars(args),
        "test_metrics": test_metrics,
        "per_skill_f1": per_skill,
        "history": history,
    }, ckpt_path)
    logger.info(f"Saved best model: {ckpt_path}")

    # Report JSON
    report = {
        "test_metrics": test_metrics,
        "per_skill_f1": per_skill,
        "training_history": history,
        "config": vars(args),
        "num_train": len(splits["train"][0]),
        "num_val": len(splits["val"][0]),
        "num_test": len(splits["test"][0]),
    }
    report_path = os.path.join(args.output_dir, "training_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved report: {report_path}")

    logger.info(f"\n{'='*60}")
    logger.info("Done! All outputs saved to: " + args.output_dir)
    logger.info(f"{'='*60}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
