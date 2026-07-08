"""
Inference pipeline: end-to-end prediction for new tickets.

Input:  raw ticket text
Output: skill probability scores + uncertainty flag
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from transformers import AutoTokenizer

from src.config import Config
from src.data.preprocess import clean_ticket_text
from src.model.classifier import TicketSkillClassifier
from src.model.skill_graph import SkillGraph
from src.active_learning.uncertainty import binary_entropy


class TicketPredictor:
    """
    End-to-end predictor: text → skill scores + uncertainty.
    Combines the classifier with graph propagation.
    """

    def __init__(
        self,
        config: Config,
        model: TicketSkillClassifier,
        tokenizer: AutoTokenizer,
        skill_graph: SkillGraph,
        thresholds: Optional[Dict[str, float]] = None,
    ):
        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        self.graph = skill_graph
        self.skill_names = skill_graph.leaf_skills
        self.thresholds = thresholds or {s: 0.5 for s in self.skill_names}
        self.device = config.training.device if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

    def predict(self, ticket_text: str) -> Dict:
        """
        Full inference for a single ticket.

        Returns:
            {
                "leaf_scores": {skill: probability},
                "all_scores": {skill: probability},  # after graph propagation
                "predicted_skills": [skill_names above threshold],
                "uncertainty": float,
                "is_confused": bool,
            }
        """
        # Step 1: Clean + encode
        clean_text = clean_ticket_text(ticket_text)
        encoding = self.tokenizer(
            clean_text,
            max_length=self.config.encoder.max_seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        # Step 3: Get probabilities
        with torch.no_grad():
            probs = self.model.predict_proba(input_ids, attention_mask)
        probs_np = probs.cpu().numpy()[0]  # (num_skills,)

        # Leaf scores
        leaf_scores = {name: float(probs_np[i]) for i, name in enumerate(self.skill_names)}

        # Step 6: Graph upward propagation
        all_scores = self.graph.propagate(
            leaf_scores,
            alpha=self.config.graph.alpha,
            clip_max=self.config.graph.clip_max,
        )

        # Step 4: Uncertainty
        H = binary_entropy(probs_np)
        uncertainty = float(H.mean())
        confused = uncertainty > self.config.active_learning.uncertainty_threshold

        # Predicted skills (above per-skill threshold)
        predicted = [
            name for name in self.skill_names
            if leaf_scores[name] >= self.thresholds.get(name, 0.5)
        ]

        return {
            "leaf_scores": leaf_scores,
            "all_scores": all_scores,
            "predicted_skills": predicted,
            "uncertainty": uncertainty,
            "is_confused": confused,
        }

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Predict for multiple tickets."""
        return [self.predict(t) for t in texts]


# ---------------------------------------------------------------------------
# Factory: load a predictor from saved checkpoint + taxonomy
# ---------------------------------------------------------------------------

def load_predictor(
    checkpoint_path: Path,
    taxonomy_path: Path,
    config: Config,
    thresholds_path: Optional[Path] = None,
) -> TicketPredictor:
    """
    Load a trained predictor from disk.

    Args:
        checkpoint_path: path to model .pt file
        taxonomy_path: path to skill_taxonomy.json
        config: Config object
        thresholds_path: optional path to per-skill thresholds JSON

    Returns:
        TicketPredictor ready for inference
    """
    # Load graph & skill names
    graph = SkillGraph(taxonomy_path)
    config.classifier.num_skills = graph.num_leaves

    device = config.training.device if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Override encoder model_name from the checkpoint if available so the right
    # architecture is built regardless of what Config defaults to.
    ckpt_args = checkpoint.get("args", {})
    if "model_name" in ckpt_args:
        config.encoder.model_name = ckpt_args["model_name"]

    # Build model & load weights
    model = TicketSkillClassifier(config.encoder, config.classifier)

    # Remap keys: run_training.py saves as TicketSkillModel (encoder.embeddings.*, encoder.encoder.*)
    # but TicketSkillClassifier expects (encoder.backbone.embeddings.*, encoder.backbone.encoder.*)
    state_dict = checkpoint["model_state_dict"]
    model_keys = set(model.state_dict().keys())

    # Detect mismatch by checking encoder keys specifically — head keys overlap so
    # checking any intersection is not reliable.
    ckpt_encoder_keys = {k for k in state_dict if k.startswith("encoder.")}
    model_encoder_keys = {k for k in model_keys if k.startswith("encoder.")}
    needs_remap = bool(ckpt_encoder_keys) and not ckpt_encoder_keys.intersection(model_encoder_keys)

    if needs_remap:
        remapped = {}
        for k, v in state_dict.items():
            if k.startswith("encoder."):
                # encoder.embeddings.* → encoder.backbone.embeddings.*
                # encoder.encoder.*    → encoder.backbone.encoder.*
                new_key = "encoder.backbone." + k[len("encoder."):]
            else:
                new_key = k
            remapped[new_key] = v
        state_dict = remapped

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        import logging as _log
        _log.getLogger(__name__).warning(f"Missing keys when loading checkpoint: {missing[:5]}")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.encoder.model_name)

    # Thresholds
    thresholds = None
    if thresholds_path and thresholds_path.exists():
        with open(thresholds_path) as f:
            thresholds = json.load(f)

    return TicketPredictor(config, model, tokenizer, graph, thresholds)
