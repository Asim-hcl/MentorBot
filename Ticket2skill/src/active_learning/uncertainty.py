"""
Step 4: Uncertainty Evaluation

Computes Multi-Label Average Entropy to identify the most informative
tickets for expert labeling.

For a single skill probability p, binary entropy:
    H(p) = -p * log2(p) - (1-p) * log2(1-p)

Total uncertainty across N skills:
    Uncertainty(z) = (1/N) * sum(H(y_i))
"""
import numpy as np
import torch


def binary_entropy(p: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Compute binary entropy H(p) element-wise.
    H(p) = -p*log2(p) - (1-p)*log2(1-p)

    Args:
        p: array of probabilities in [0, 1], any shape
    Returns:
        H: same shape as p, entropy values in [0, 1]
    """
    p = np.clip(p, eps, 1.0 - eps)
    return -p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p)


def multi_label_uncertainty(probs: np.ndarray) -> np.ndarray:
    """
    Step 4: Multi-Label Average Entropy.

    Args:
        probs: (batch, num_skills) — predicted probabilities per skill
    Returns:
        uncertainty: (batch,) — average entropy across skills per ticket
    """
    H = binary_entropy(probs)                  # (batch, num_skills)
    uncertainty = H.mean(axis=1)               # (batch,)
    return uncertainty


def is_confused(uncertainty: float, threshold: float = 0.6) -> bool:
    """Numeric output flag: True if model is confused about this ticket."""
    return uncertainty > threshold


@torch.no_grad()
def compute_uncertainty_batch(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: str = "cuda",
) -> tuple:
    """
    Run the model over a DataLoader and return (ticket_ids, probabilities, uncertainties).

    Args:
        model: TicketSkillClassifier in eval mode
        dataloader: DataLoader of unlabeled tickets
        device: "cuda" or "cpu"

    Returns:
        ticket_ids: list of str
        all_probs: np.ndarray (n_samples, n_skills)
        all_uncertainty: np.ndarray (n_samples,)
    """
    model.eval()
    all_probs = []
    all_ids = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        probs = model.predict_proba(input_ids, attention_mask)
        all_probs.append(probs.cpu().numpy())
        all_ids.extend(batch["ticket_id"])

    all_probs = np.concatenate(all_probs, axis=0)
    all_uncertainty = multi_label_uncertainty(all_probs)

    return all_ids, all_probs, all_uncertainty
