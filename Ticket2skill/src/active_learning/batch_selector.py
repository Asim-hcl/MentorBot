"""
Step 5: Batch Selection & Expert Auditing

Ranks unlabeled tickets by uncertainty and selects the top-B
most informative ones for expert review.
"""
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class SelectedTicket:
    """A ticket selected for expert review."""
    ticket_id: str
    uncertainty: float
    predicted_probs: np.ndarray    # (num_skills,)
    rank: int


def select_top_b(
    ticket_ids: List[str],
    uncertainties: np.ndarray,
    probs: np.ndarray,
    B: int = 50,
) -> Tuple[List[SelectedTicket], np.ndarray]:
    """
    Step 5: Select top-B most uncertain tickets.

    Args:
        ticket_ids: list of ticket IDs (length n)
        uncertainties: (n,) uncertainty scores
        probs: (n, num_skills) predicted probabilities
        B: number of tickets to select

    Returns:
        selected: list of SelectedTicket objects
        indices: numpy array of selected indices (for pool management)
    """
    B = min(B, len(ticket_ids))

    # Rank by descending uncertainty
    ranked_indices = np.argsort(uncertainties)[::-1]
    top_indices = ranked_indices[:B]

    selected = []
    for rank, idx in enumerate(top_indices):
        selected.append(SelectedTicket(
            ticket_id=ticket_ids[idx],
            uncertainty=float(uncertainties[idx]),
            predicted_probs=probs[idx],
            rank=rank,
        ))

    return selected, top_indices


def format_for_review(
    selected: List[SelectedTicket],
    skill_names: List[str],
    top_k_skills: int = 5,
) -> List[dict]:
    """
    Format selected tickets for the expert annotation interface.
    Shows the ticket ID, uncertainty, and top-K predicted skills.
    """
    review_items = []
    for ticket in selected:
        # Get top-K predicted skills by probability
        top_k_idx = np.argsort(ticket.predicted_probs)[::-1][:top_k_skills]
        suggested_skills = [
            {"skill": skill_names[i], "confidence": float(ticket.predicted_probs[i])}
            for i in top_k_idx
        ]

        review_items.append({
            "ticket_id": ticket.ticket_id,
            "uncertainty": ticket.uncertainty,
            "rank": ticket.rank,
            "suggested_skills": suggested_skills,
        })

    return review_items
