"""
run_al_cycle.py — Active Learning cycle manager.

This script handles the full AL workflow:

  STEP A: Prepare pools from raw data (first time only)
    python run_al_cycle.py prepare

  STEP B: Score unlabeled pool → export top-B uncertain tickets for review
    python run_al_cycle.py select

  STEP C: After expert reviews pending_review.xlsx → retrain with new labels
    python run_al_cycle.py retrain

  STEP D: Check status of the AL process
    python run_al_cycle.py status

Workflow:
  1. Run `prepare` once to split your data into labeled/unlabeled pools
  2. Run `select` to get the most uncertain tickets → outputs pending_review.xlsx
  3. Expert opens pending_review.xlsx, fills in skill columns (1/0)
  4. Expert saves as reviewed_batch.xlsx in data/processed/
  5. Run `retrain` to incorporate labels and retrain the model
  6. Repeat steps 2-5 until convergence
"""
import argparse
import json
import logging
import os
import sys
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent

SKILL_NAMES = [
    "python", "javascript", "java", "sql",
    "devops_cicd", "docker_kubernetes", "aws_cloud",
    "machine_learning", "data_engineering",
    "react_frontend", "nodejs_backend",
    "security", "networking",
    "database_admin", "api_development",
    "qa_testing", "linux_sysadmin", "microservices",
]


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_al_state_path():
    return PROJECT_ROOT / "data" / "processed" / "al_state.json"


def load_al_state():
    path = get_al_state_path()
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {"round": 0, "history": []}


def save_al_state(state):
    path = get_al_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(state, f, indent=2)


# ──────────────────────────────────────────────────────────────
# STEP A: Prepare — split raw xlsx into labeled & unlabeled pools
# ──────────────────────────────────────────────────────────────

def cmd_prepare(args):
    """Split raw dataset into labeled pool (L) and unlabeled pool (U)."""
    raw_path = PROJECT_ROOT / "data" / "raw" / "ticket_skill_mapping_1100.xlsx"
    if args.data:
        raw_path = Path(args.data)

    df = pd.read_excel(raw_path, header=1)
    logger.info(f"Loaded {len(df)} rows from {raw_path}")

    # Build text column
    if "new_ticket_text" in df.columns:
        df["text"] = df["new_ticket_text"].fillna(
            df["title"].fillna("") + " " + df["description"].fillna("")
        )
    else:
        df["text"] = df["title"].fillna("") + " " + df["description"].fillna("")

    # Split: rows with verified_skills → labeled, without → unlabeled
    has_labels = df["verified_skills"].notna()
    labeled_df = df[has_labels].copy().reset_index(drop=True)
    unlabeled_df = df[~has_labels].copy().reset_index(drop=True)

    # Build multi-hot columns for labeled
    for skill in SKILL_NAMES:
        labeled_df[skill] = labeled_df["verified_skills"].apply(
            lambda x: 1 if skill in str(x).split("|") else 0
        )

    # Keep only needed columns
    labeled_out = labeled_df[["ticket_id", "text"] + SKILL_NAMES].copy()
    unlabeled_out = unlabeled_df[["ticket_id", "text"]].copy()

    # Save
    proc_dir = PROJECT_ROOT / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    labeled_out.to_parquet(proc_dir / "labeled_pool.parquet", index=False)
    unlabeled_out.to_parquet(proc_dir / "unlabeled_pool.parquet", index=False)

    # Initialize AL state
    save_al_state({"round": 0, "history": []})

    logger.info(f"Labeled pool:   {len(labeled_out)} tickets → labeled_pool.parquet")
    logger.info(f"Unlabeled pool: {len(unlabeled_out)} tickets → unlabeled_pool.parquet")
    logger.info("Pools ready. Next: run `python run_al_cycle.py select`")


# ──────────────────────────────────────────────────────────────
# STEP B: Select — score unlabeled pool, export top-B for review
# ──────────────────────────────────────────────────────────────

def cmd_select(args):
    """Score unlabeled tickets and export the most uncertain ones for expert review."""
    from transformers import AutoTokenizer
    from src.active_learning.uncertainty import binary_entropy

    proc_dir = PROJECT_ROOT / "data" / "processed"
    device = get_device()
    B = args.batch_size

    # Load checkpoint
    ckpt_path = PROJECT_ROOT / "outputs" / "best_model.pt"
    if not ckpt_path.exists():
        logger.error("No model checkpoint found at outputs/best_model.pt. Run training first.")
        sys.exit(1)

    # Load unlabeled pool
    unlabeled_path = proc_dir / "unlabeled_pool.parquet"
    if not unlabeled_path.exists():
        logger.error("No unlabeled pool. Run `python run_al_cycle.py prepare` first.")
        sys.exit(1)

    unlabeled_df = pd.read_parquet(unlabeled_path)
    if len(unlabeled_df) == 0:
        logger.info("Unlabeled pool is empty — all tickets have been labeled!")
        return

    logger.info(f"Unlabeled pool: {len(unlabeled_df)} tickets")

    # Load model (using run_training's TicketSkillModel architecture)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    from run_training import TicketSkillModel
    model = TicketSkillModel(
        model_name="roberta-base",
        num_skills=len(SKILL_NAMES),
        hidden_dim=256,
        dropout=0.3,
        freeze_layers=8,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained("roberta-base")

    # Score each unlabeled ticket
    all_probs = []
    batch_size = 16

    with torch.no_grad():
        for i in range(0, len(unlabeled_df), batch_size):
            batch_texts = unlabeled_df["text"].iloc[i:i+batch_size].tolist()
            enc = tokenizer(
                batch_texts, max_length=256, padding="max_length",
                truncation=True, return_tensors="pt",
            )
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            probs = model.predict_proba(ids, mask).cpu().numpy()
            all_probs.append(probs)

    all_probs = np.concatenate(all_probs, axis=0)

    # Compute uncertainty (Step 4: Multi-Label Average Entropy)
    H = binary_entropy(all_probs)
    uncertainties = H.mean(axis=1)

    # Select top-B (Step 5)
    B = min(B, len(unlabeled_df))
    top_indices = np.argsort(uncertainties)[::-1][:B]

    # Build review spreadsheet
    review_rows = []
    for rank, idx in enumerate(top_indices):
        row = {
            "rank": rank + 1,
            "ticket_id": unlabeled_df.iloc[idx]["ticket_id"],
            "text": unlabeled_df.iloc[idx]["text"],
            "uncertainty": round(float(uncertainties[idx]), 4),
        }
        # Add model's suggested probabilities
        for j, skill in enumerate(SKILL_NAMES):
            row[f"prob_{skill}"] = round(float(all_probs[idx, j]), 3)
        # Add empty columns for expert to fill (1 or 0)
        for skill in SKILL_NAMES:
            row[skill] = ""
        review_rows.append(row)

    review_df = pd.DataFrame(review_rows)

    # Save as xlsx for expert review
    review_path = proc_dir / "pending_review.xlsx"
    review_df.to_excel(review_path, index=False)

    state = load_al_state()
    logger.info(f"\n{'='*60}")
    logger.info(f"AL Round {state['round'] + 1}: Selected {B} tickets for review")
    logger.info(f"Avg uncertainty of selected: {uncertainties[top_indices].mean():.4f}")
    logger.info(f"Avg uncertainty of pool:     {uncertainties.mean():.4f}")
    logger.info(f"\nExported to: {review_path}")
    logger.info(f"{'='*60}")
    logger.info(f"\nNEXT STEPS:")
    logger.info(f"  1. Open {review_path}")
    logger.info(f"  2. Fill skill columns with 1 (needed) or 0 (not needed)")
    logger.info(f"     The prob_* columns show model suggestions to help you")
    logger.info(f"  3. Save as: data/processed/reviewed_batch.xlsx")
    logger.info(f"  4. Run: python run_al_cycle.py retrain")


# ──────────────────────────────────────────────────────────────
# STEP C: Retrain — incorporate expert labels, retrain model
# ──────────────────────────────────────────────────────────────

def cmd_retrain(args):
    """Incorporate reviewed labels into labeled pool and retrain."""
    proc_dir = PROJECT_ROOT / "data" / "processed"

    # Load expert-reviewed batch
    reviewed_path = proc_dir / "reviewed_batch.xlsx"
    if not reviewed_path.exists():
        logger.error(
            f"No reviewed batch found at {reviewed_path}.\n"
            f"Complete expert review first, save as reviewed_batch.xlsx"
        )
        sys.exit(1)

    reviewed_df = pd.read_excel(reviewed_path)

    # Validate: skill columns must have 0/1 values
    for skill in SKILL_NAMES:
        if skill not in reviewed_df.columns:
            logger.error(f"Missing skill column: {skill}")
            sys.exit(1)
        # Convert to int, treating empty/NaN as 0
        reviewed_df[skill] = pd.to_numeric(reviewed_df[skill], errors="coerce").fillna(0).astype(int)

    reviewed_ids = set(reviewed_df["ticket_id"].tolist())
    logger.info(f"Reviewed batch: {len(reviewed_df)} tickets")

    # Step 6: Data Relocation
    # Append reviewed tickets to labeled pool
    labeled_df = pd.read_parquet(proc_dir / "labeled_pool.parquet")
    new_labeled = reviewed_df[["ticket_id", "text"] + SKILL_NAMES].copy()
    labeled_df = pd.concat([labeled_df, new_labeled], ignore_index=True)
    labeled_df.to_parquet(proc_dir / "labeled_pool.parquet", index=False)

    # Remove from unlabeled pool
    unlabeled_df = pd.read_parquet(proc_dir / "unlabeled_pool.parquet")
    unlabeled_df = unlabeled_df[~unlabeled_df["ticket_id"].isin(reviewed_ids)].reset_index(drop=True)
    unlabeled_df.to_parquet(proc_dir / "unlabeled_pool.parquet", index=False)

    logger.info(f"Labeled pool:   {len(labeled_df)} tickets (added {len(reviewed_ids)})")
    logger.info(f"Unlabeled pool: {len(unlabeled_df)} remaining")

    # Archive the reviewed batch
    state = load_al_state()
    round_num = state["round"] + 1
    archive_dir = proc_dir / "review_archive"
    archive_dir.mkdir(exist_ok=True)
    reviewed_df.to_excel(archive_dir / f"round_{round_num:03d}.xlsx", index=False)

    # Retrain from labeled pool
    logger.info(f"\n{'='*60}")
    logger.info(f"Retraining model (AL round {round_num})...")
    logger.info(f"{'='*60}")

    # Call run_training with the labeled pool
    output_dir = PROJECT_ROOT / "outputs"
    round_output = output_dir / f"round_{round_num:03d}"
    round_output.mkdir(parents=True, exist_ok=True)

    # Build train command using run_training's data format
    # First, export labeled pool as xlsx for run_training
    temp_xlsx = proc_dir / "labeled_for_training.xlsx"
    _export_labeled_as_xlsx(labeled_df, temp_xlsx)

    # Import and run training
    sys.argv = [
        "run_training.py",
        "--data", str(temp_xlsx),
        "--output_dir", str(round_output),
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
    ]
    if not torch.cuda.is_available():
        sys.argv.append("--cpu")

    from run_training import main as train_main
    train_main()

    # Copy best model to main outputs
    import shutil
    round_ckpt = round_output / "best_model.pt"
    if round_ckpt.exists():
        shutil.copy2(round_ckpt, output_dir / "best_model.pt")
        logger.info(f"Updated outputs/best_model.pt from round {round_num}")

    # Load test metrics from this round
    report_path = round_output / "training_report.json"
    round_metrics = {}
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)
            round_metrics = report.get("test_metrics", {})

    # Update AL state
    state["round"] = round_num
    state["history"].append({
        "round": round_num,
        "num_labeled": len(labeled_df),
        "num_unlabeled": len(unlabeled_df),
        "num_added": len(reviewed_ids),
        "test_metrics": round_metrics,
    })
    save_al_state(state)

    # Clean up
    reviewed_path.unlink(missing_ok=True)
    temp_xlsx.unlink(missing_ok=True)

    # Check stopping criteria
    _check_stopping(state)

    logger.info(f"\nRound {round_num} complete. Outputs saved to: {round_output}")
    logger.info(f"Next: run `python run_al_cycle.py select` for the next round")


def _export_labeled_as_xlsx(labeled_df, output_path):
    """
    Convert the labeled parquet format back to the xlsx format
    that run_training.py expects (with header rows and verified_skills column).
    """
    export = labeled_df.copy()

    # Build verified_skills from multi-hot columns
    def skills_to_str(row):
        skills = [s for s in SKILL_NAMES if row.get(s, 0) == 1]
        return "|".join(skills) if skills else np.nan

    export["verified_skills"] = export.apply(skills_to_str, axis=1)
    export["new_ticket_text"] = export["text"]

    # Add dummy columns that run_training expects
    export["title"] = ""
    export["description"] = ""
    export["category"] = "Bug"
    export["priority"] = "Medium"
    export["submitted_date"] = "2026-01-01"
    export["department"] = "Engineering"
    export["status"] = "Resolved"
    export["resolution_time_hrs"] = 0
    export["confusion_flag"] = 0

    # Add prob columns (zeros — they're example outputs, not used in training)
    for skill in SKILL_NAMES:
        export[f"prob_{skill}"] = 0.0

    # Reorder columns to match expected format
    cols = [
        "ticket_id", "title", "description", "category", "priority",
        "submitted_date", "department", "status", "resolution_time_hrs",
        "new_ticket_text", "verified_skills",
    ] + [f"prob_{s}" for s in SKILL_NAMES] + ["confusion_flag"]

    export = export[cols]

    # Write with the two-row header that run_training expects (header=1)
    # Row 0: group headers, Row 1: column names
    header_row = ["Ticket Metadata"] + [""] * 9 + ["Ground-Truth Labels"] + \
                 ["Skill Probability Scores  [Model Output]"] + [""] * (len(SKILL_NAMES) - 1) + [""]

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        # Write header groups in row 0
        header_df = pd.DataFrame([header_row], columns=export.columns)
        combined = pd.concat([header_df, export], ignore_index=True)
        combined.to_excel(writer, index=False, header=True)

    # Actually, simpler: just write with column names as row 1 format
    # run_training reads with header=1, so we need row 0 = group, row 1 = columns
    # Let's just use the straightforward approach
    export.to_excel(output_path, index=False, startrow=1)

    # Now add the group header row
    from openpyxl import load_workbook
    wb = load_workbook(output_path)
    ws = wb.active
    ws.insert_rows(1)
    ws.cell(row=1, column=1, value="Ticket Metadata")
    ws.cell(row=1, column=11, value="Ground-Truth Labels")
    ws.cell(row=1, column=12, value="Skill Probability Scores  [Model Output]")
    wb.save(output_path)


def _check_stopping(state):
    """Check if AL should stop."""
    history = state["history"]
    if len(history) < 2:
        return

    prev = history[-2].get("test_metrics", {}).get("macro_f1", 0)
    curr = history[-1].get("test_metrics", {}).get("macro_f1", 0)
    delta = curr - prev

    if delta < 0.005 and len(history) >= 3:
        logger.info(f"\n⚠ F1 plateau detected: {prev:.4f} → {curr:.4f} (delta={delta:.4f})")
        logger.info(f"  Consider stopping AL — the model may have converged.")
    else:
        logger.info(f"\nF1 change: {prev:.4f} → {curr:.4f} (delta={+delta:.4f})")


# ──────────────────────────────────────────────────────────────
# STEP D: Status — show current AL state
# ──────────────────────────────────────────────────────────────

def cmd_status(args):
    """Show current state of the active learning process."""
    proc_dir = PROJECT_ROOT / "data" / "processed"
    state = load_al_state()

    # Pool sizes
    labeled_count = 0
    unlabeled_count = 0
    if (proc_dir / "labeled_pool.parquet").exists():
        labeled_count = len(pd.read_parquet(proc_dir / "labeled_pool.parquet"))
    if (proc_dir / "unlabeled_pool.parquet").exists():
        unlabeled_count = len(pd.read_parquet(proc_dir / "unlabeled_pool.parquet"))

    pending = (proc_dir / "pending_review.xlsx").exists()
    reviewed = (proc_dir / "reviewed_batch.xlsx").exists()

    print(f"\n{'='*60}")
    print(f"  ACTIVE LEARNING STATUS")
    print(f"{'='*60}")
    print(f"  Current round:    {state['round']}")
    print(f"  Labeled pool:     {labeled_count} tickets")
    print(f"  Unlabeled pool:   {unlabeled_count} tickets")
    print(f"  Pending review:   {'YES' if pending else 'no'}")
    print(f"  Reviewed ready:   {'YES → run retrain' if reviewed else 'no'}")
    print(f"{'='*60}")

    if state["history"]:
        print(f"\n  Round History:")
        print(f"  {'Round':>5}  {'Added':>5}  {'Total L':>7}  {'Remain U':>8}  {'macro-F1':>8}  {'micro-F1':>8}")
        print(f"  {'-'*50}")
        for h in state["history"]:
            m = h.get("test_metrics", {})
            print(
                f"  {h['round']:5d}  {h['num_added']:5d}  {h['num_labeled']:7d}  "
                f"{h['num_unlabeled']:8d}  {m.get('macro_f1', 0):8.4f}  {m.get('micro_f1', 0):8.4f}"
            )

    print(f"\n  Next action:", end=" ")
    if not (proc_dir / "labeled_pool.parquet").exists():
        print("run `python run_al_cycle.py prepare`")
    elif pending and not reviewed:
        print("expert reviews pending_review.xlsx → save as reviewed_batch.xlsx")
    elif reviewed:
        print("run `python run_al_cycle.py retrain`")
    elif unlabeled_count > 0:
        print("run `python run_al_cycle.py select`")
    else:
        print("all tickets labeled — AL complete!")
    print()


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Active Learning Cycle Manager")
    sub = parser.add_subparsers(dest="command")

    p_prep = sub.add_parser("prepare", help="Split raw data into labeled/unlabeled pools")
    p_prep.add_argument("--data", help="Path to raw xlsx file")

    p_sel = sub.add_parser("select", help="Select most uncertain tickets for review")
    p_sel.add_argument("--batch_size", "-B", type=int, default=50, help="Tickets per batch")

    p_ret = sub.add_parser("retrain", help="Incorporate reviewed labels and retrain")
    p_ret.add_argument("--epochs", type=int, default=10)
    p_ret.add_argument("--batch_size", type=int, default=16)

    p_stat = sub.add_parser("status", help="Show AL status")

    args = parser.parse_args()

    if args.command == "prepare":
        cmd_prepare(args)
    elif args.command == "select":
        cmd_select(args)
    elif args.command == "retrain":
        cmd_retrain(args)
    elif args.command == "status":
        cmd_status(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
