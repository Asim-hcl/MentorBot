"""
Main entry point: run the full Ticket-to-Skill pipeline.

Usage:
    # Bootstrap training on seed data
    python main.py bootstrap

    # Run one active learning round
    python main.py al_round

    # Predict on a single ticket
    main.py predict "ticket query" --checkpoint outputs/best_model.pt

"""
import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from src.config import Config
from src.data.dataset import load_skill_names
from src.model.classifier import TicketSkillClassifier
from src.model.skill_graph import SkillGraph, create_sample_taxonomy
from src.train import train_model, save_checkpoint, load_checkpoint, set_seed
from src.predict import load_predictor
from src.active_learning.loop import ActiveLearningLoop

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def cmd_init(config: Config):
    """Initialize project: create sample taxonomy and empty pools."""
    taxonomy_path = config.paths.skill_taxonomy
    if not taxonomy_path.exists():
        create_sample_taxonomy(taxonomy_path)
        logger.info(f"Created sample taxonomy at {taxonomy_path}")
    else:
        logger.info(f"Taxonomy already exists at {taxonomy_path}")

    # Create empty pool templates
    skill_names = load_skill_names(taxonomy_path)
    cols = ["ticket_id", "text"] + skill_names

    labeled_path = config.paths.data_processed / "labeled_pool.parquet"
    unlabeled_path = config.paths.data_processed / "unlabeled_pool.parquet"

    if not labeled_path.exists():
        pd.DataFrame(columns=cols).to_parquet(labeled_path, index=False)
        logger.info(f"Created empty labeled pool: {labeled_path}")

    if not unlabeled_path.exists():
        pd.DataFrame(columns=["ticket_id", "text"]).to_parquet(unlabeled_path, index=False)
        logger.info(f"Created empty unlabeled pool: {unlabeled_path}")

    logger.info(f"Initialized with {len(skill_names)} leaf skills.")


def cmd_bootstrap(config: Config):
    """Step 2: Train on the seed labeled dataset."""
    set_seed(config.training.seed)

    skill_names = load_skill_names(config.paths.skill_taxonomy)
    config.classifier.num_skills = len(skill_names)

    tokenizer = AutoTokenizer.from_pretrained(config.encoder.model_name)

    # Load labeled data
    labeled_path = config.paths.data_processed / "labeled_pool.parquet"
    labeled_df = pd.read_parquet(labeled_path)
    if len(labeled_df) == 0:
        logger.error("Labeled pool is empty. Add seed data first.")
        sys.exit(1)

    logger.info(f"Bootstrap training on {len(labeled_df)} labeled tickets, {len(skill_names)} skills.")

    model = TicketSkillClassifier(config.encoder, config.classifier)
    metrics = train_model(model, labeled_df, skill_names, tokenizer, config)

    ckpt_path = config.paths.checkpoints / "bootstrap.pt"
    save_checkpoint(model, ckpt_path, extra={"skill_names": skill_names, "metrics": metrics})
    logger.info(f"Bootstrap complete. Best macro-F1: {metrics['best_macro_f1']:.4f}")


def cmd_al_round(config: Config):
    """Run one active learning round."""
    set_seed(config.training.seed)

    skill_names = load_skill_names(config.paths.skill_taxonomy)
    config.classifier.num_skills = len(skill_names)

    tokenizer = AutoTokenizer.from_pretrained(config.encoder.model_name)

    # Load model
    ckpt_path = config.paths.checkpoints / "latest.pt"
    if not ckpt_path.exists():
        ckpt_path = config.paths.checkpoints / "best_model.pt"
    if not ckpt_path.exists():
        logger.error("No checkpoint found. Run bootstrap first.")
        sys.exit(1)

    model = TicketSkillClassifier(config.encoder, config.classifier)
    load_checkpoint(model, ckpt_path, device=config.training.device)

    # Load pools
    labeled_df = pd.read_parquet(config.paths.data_processed / "labeled_pool.parquet")
    unlabeled_df = pd.read_parquet(config.paths.data_processed / "unlabeled_pool.parquet")

    al_loop = ActiveLearningLoop(config, skill_names, labeled_df, unlabeled_df)

    def train_fn(model, df, skills, tok):
        return train_model(model, df, skills, tok, config)

    def eval_fn(model, df, skills, tok):
        from src.evaluate import evaluate_model
        from src.data.dataset import TicketDataset
        from torch.utils.data import DataLoader
        import numpy as np
        ds = TicketDataset(
            texts=df["text"].tolist(),
            labels=df[skills].values.astype(np.float32),
            ticket_ids=df["ticket_id"].tolist(),
            tokenizer=tok,
            max_length=config.encoder.max_seq_length,
        )
        loader = DataLoader(ds, batch_size=config.training.batch_size, shuffle=False)
        device = config.training.device if __import__("torch").cuda.is_available() else "cpu"
        return evaluate_model(model, loader, skills, device)

    result = al_loop.run_round(model, train_fn, eval_fn, tokenizer)

    # Save selected tickets for expert review
    review_path = config.paths.data_processed / "pending_review.json"
    with open(review_path, "w") as f:
        json.dump(result["selected_for_review"], f, indent=2)
    logger.info(f"Saved {len(result['selected_for_review'])} tickets for review → {review_path}")

    # Save updated model
    save_checkpoint(model, config.paths.checkpoints / "latest.pt",
                    extra={"skill_names": skill_names, "al_round": result["round"]})

    # Save pool state
    al_loop.save_pools(config.paths.data_processed)


def cmd_predict(config: Config, ticket_text: str, checkpoint: str = None):
    """Predict skills for a single ticket."""
    if checkpoint:
        ckpt_path = Path(checkpoint)
    else:
        ckpt_path = config.paths.checkpoints / "latest.pt"
        if not ckpt_path.exists():
            ckpt_path = config.paths.checkpoints / "best_model.pt"

    if not ckpt_path.exists():
        logger.error(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    logger.info(f"Loading model from: {ckpt_path}")
    predictor = load_predictor(ckpt_path, config.paths.skill_taxonomy, config)
    result = predictor.predict(ticket_text)

    print("\n=== Prediction ===")
    print(f"Uncertainty: {result['uncertainty']:.4f} {'(CONFUSED)' if result['is_confused'] else '(OK)'}")
    print(f"\nPredicted skills: {result['predicted_skills']}")
    print("\nLeaf skill scores:")
    for skill, score in sorted(result["leaf_scores"].items(), key=lambda x: -x[1]):
        bar = "█" * int(score * 20)
        print(f"  {skill:30s} {score:.3f} {bar}")
    print("\nPropagated scores (top-10):")
    top = sorted(result["all_scores"].items(), key=lambda x: -x[1])[:10]
    for skill, score in top:
        print(f"  {skill:30s} {score:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Ticket-to-Skill Mapping System")
    parser.add_argument("command", choices=["init", "bootstrap", "al_round", "predict"])
    parser.add_argument("text", nargs="?", default="", help="Ticket text (for predict command)")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to a specific model checkpoint .pt file (for predict command)")
    args = parser.parse_args()

    config = Config()

    if args.command == "init":
        cmd_init(config)
    elif args.command == "bootstrap":
        cmd_bootstrap(config)
    elif args.command == "al_round":
        cmd_al_round(config)
    elif args.command == "predict":
        if not args.text:
            logger.error("Provide ticket text for prediction.")
            sys.exit(1)
        cmd_predict(config, args.text, checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
