"""
Full Active Learning Loop orchestration.

Coordinates Steps 2–6:
  1. Train on labeled pool L (bootstrap or retrain)
  2. Score unlabeled pool U
  3. Select top-B uncertain tickets
  4. (Expert labels them externally)
  5. Move labeled tickets from U → L
  6. Repeat until stopping criteria met
"""
import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import Config
from src.active_learning.uncertainty import compute_uncertainty_batch, multi_label_uncertainty
from src.active_learning.batch_selector import select_top_b, format_for_review

logger = logging.getLogger(__name__)


class ActiveLearningLoop:
    """
    Manages the labeled/unlabeled pools and the iterative
    train → score → select → relabel cycle.
    """

    def __init__(
        self,
        config: Config,
        skill_names: List[str],
        labeled_df: pd.DataFrame,
        unlabeled_df: pd.DataFrame,
    ):
        """
        Args:
            config: full Config object
            skill_names: list of leaf skill names (columns in labeled_df)
            labeled_df: DataFrame with columns [ticket_id, text, skill_1, ..., skill_N]
            unlabeled_df: DataFrame with columns [ticket_id, text]
        """
        self.config = config
        self.skill_names = skill_names
        self.labeled_df = labeled_df.copy()
        self.unlabeled_df = unlabeled_df.copy()
        self.history: List[Dict] = []  # per-round metrics

    @property
    def num_labeled(self) -> int:
        return len(self.labeled_df)

    @property
    def num_unlabeled(self) -> int:
        return len(self.unlabeled_df)

    def run_round(
        self,
        model: torch.nn.Module,
        train_fn: Callable,
        eval_fn: Callable,
        tokenizer,
    ) -> Dict:
        """
        Execute one AL round:
          1. Train model on current labeled pool
          2. Score unlabeled pool
          3. Select top-B
          4. Return selected tickets for expert review

        Args:
            model: TicketSkillClassifier
            train_fn: callable(model, labeled_df, skill_names, tokenizer) → metrics
            eval_fn: callable(model, val_df, skill_names, tokenizer) → metrics
            tokenizer: HuggingFace tokenizer

        Returns:
            round_result dict with keys:
                train_metrics, val_metrics, selected_for_review, avg_uncertainty
        """
        round_num = len(self.history) + 1
        logger.info(f"=== Active Learning Round {round_num} ===")
        logger.info(f"Labeled pool: {self.num_labeled}, Unlabeled pool: {self.num_unlabeled}")

        # Step 2/3: Train on labeled pool
        train_metrics = train_fn(model, self.labeled_df, self.skill_names, tokenizer)

        # Evaluate on held-out validation
        val_metrics = eval_fn(model, self.labeled_df, self.skill_names, tokenizer)

        # Step 3/4: Score unlabeled pool
        if self.num_unlabeled == 0:
            logger.info("No unlabeled tickets remaining.")
            result = {
                "round": round_num,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "selected_for_review": [],
                "avg_uncertainty": 0.0,
            }
            self.history.append(result)
            return result

        from src.data.dataset import TicketDataset
        unlabeled_ds = TicketDataset(
            texts=self.unlabeled_df["text"].tolist(),
            labels=None,
            ticket_ids=self.unlabeled_df["ticket_id"].tolist(),
            tokenizer=tokenizer,
            max_length=self.config.encoder.max_seq_length,
        )
        unlabeled_loader = DataLoader(
            unlabeled_ds,
            batch_size=self.config.training.batch_size,
            shuffle=False,
        )

        device = self.config.training.device
        ticket_ids, probs, uncertainties = compute_uncertainty_batch(
            model, unlabeled_loader, device=device,
        )

        # Step 5: Select top-B
        B = self.config.active_learning.batch_size_B
        selected, indices = select_top_b(ticket_ids, uncertainties, probs, B=B)
        review_items = format_for_review(selected, self.skill_names)

        avg_unc = float(uncertainties.mean())
        logger.info(f"Avg uncertainty: {avg_unc:.4f}, Top-B avg: {uncertainties[indices].mean():.4f}")

        result = {
            "round": round_num,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "selected_for_review": review_items,
            "avg_uncertainty": avg_unc,
            "num_labeled": self.num_labeled,
            "num_unlabeled": self.num_unlabeled,
        }
        self.history.append(result)
        return result

    def incorporate_labels(self, expert_labels: pd.DataFrame):
        """
        Step 6: Data Relocation.
        Move expert-labeled tickets from U → L.

        Args:
            expert_labels: DataFrame with columns [ticket_id, text, skill_1, ..., skill_N]
                           These are the B tickets the expert just labeled.
        """
        labeled_ids = set(expert_labels["ticket_id"].tolist())

        # Append to labeled pool
        self.labeled_df = pd.concat(
            [self.labeled_df, expert_labels], ignore_index=True
        )

        # Remove from unlabeled pool
        self.unlabeled_df = self.unlabeled_df[
            ~self.unlabeled_df["ticket_id"].isin(labeled_ids)
        ].reset_index(drop=True)

        logger.info(
            f"Incorporated {len(labeled_ids)} labels. "
            f"L={self.num_labeled}, U={self.num_unlabeled}"
        )

    def should_stop(self) -> bool:
        """Check stopping criteria."""
        al_cfg = self.config.active_learning

        # Max rounds
        if len(self.history) >= al_cfg.max_rounds:
            logger.info("Stopping: max rounds reached.")
            return True

        # No unlabeled tickets left
        if self.num_unlabeled == 0:
            logger.info("Stopping: unlabeled pool exhausted.")
            return True

        # F1 plateau
        if len(self.history) >= 2:
            prev_f1 = self.history[-2].get("val_metrics", {}).get("macro_f1", 0)
            curr_f1 = self.history[-1].get("val_metrics", {}).get("macro_f1", 0)
            if curr_f1 - prev_f1 < al_cfg.stopping_f1_delta:
                logger.info(
                    f"Stopping: F1 plateau ({prev_f1:.4f} → {curr_f1:.4f}, "
                    f"delta < {al_cfg.stopping_f1_delta})"
                )
                return True

        return False

    def save_pools(self, output_dir: Path):
        """Save current state of labeled/unlabeled pools."""
        output_dir.mkdir(parents=True, exist_ok=True)
        self.labeled_df.to_parquet(output_dir / "labeled_pool.parquet", index=False)
        self.unlabeled_df.to_parquet(output_dir / "unlabeled_pool.parquet", index=False)
        logger.info(f"Pools saved to {output_dir}")
