"""
Step 6 (partial): Skill taxonomy as a DAG + upward propagation.

The skill taxonomy is a tree/DAG where leaf nodes are the skills
the classifier predicts. After prediction, scores propagate upward:
    parent_score += alpha * child_score

This lets us infer higher-level competency requirements from
leaf-level predictions.
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np


class SkillGraph:
    """
    Directed Acyclic Graph of skills.
    Edges point from child → parent (propagation direction).
    """

    def __init__(self, taxonomy_path: Optional[Path] = None):
        self.G = nx.DiGraph()
        self._leaf_names: List[str] = []
        self._all_names: List[str] = []
        if taxonomy_path:
            self.load_taxonomy(taxonomy_path)

    # ------------------------------------------------------------------
    # Build graph from taxonomy JSON
    # ------------------------------------------------------------------

    def load_taxonomy(self, path: Path):
        """
        Expected JSON format (nested dict):
        {
            "Networking": {
                "DNS_Resolution": {},
                "Firewall_Configuration": {},
                ...
            },
            "Software": { ... }
        }
        Empty dict = leaf node.
        """
        with open(path) as f:
            taxonomy = json.load(f)
        self.G.clear()
        self._leaf_names = []
        self._build(taxonomy, parent=None)
        self._all_names = list(nx.topological_sort(self.G))

    def _build(self, node: dict, parent: Optional[str]):
        for name, children in node.items():
            self.G.add_node(name)
            if parent is not None:
                self.G.add_edge(name, parent)  # child → parent
            if children:
                self._build(children, parent=name)
            else:
                self._leaf_names.append(name)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def leaf_skills(self) -> List[str]:
        return list(self._leaf_names)

    @property
    def all_skills(self) -> List[str]:
        return list(self._all_names)

    @property
    def num_leaves(self) -> int:
        return len(self._leaf_names)

    def parent_of(self, skill: str) -> Optional[str]:
        successors = list(self.G.successors(skill))  # child→parent edges
        return successors[0] if successors else None

    def children_of(self, skill: str) -> List[str]:
        return list(self.G.predecessors(skill))  # reverse: parent←child

    # ------------------------------------------------------------------
    # Step 6: Upward propagation
    # ------------------------------------------------------------------

    def propagate(
        self,
        leaf_scores: Dict[str, float],
        alpha: float = 0.3,
        clip_max: float = 1.0,
    ) -> Dict[str, float]:
        """
        Given leaf-level probability scores, propagate upward through
        the hierarchy:
            parent_score += alpha * child_score

        Args:
            leaf_scores: {leaf_skill_name: probability}
            alpha: propagation weight
            clip_max: max score after propagation

        Returns:
            scores: {all_skill_name: probability}  (leaves + internal nodes)
        """
        scores: Dict[str, float] = {}

        # Initialize leaves
        for name in self._leaf_names:
            scores[name] = leaf_scores.get(name, 0.0)

        # Process in topological order (leaves first, root last)
        for node in nx.topological_sort(self.G):
            if node not in scores:
                scores[node] = 0.0
            # propagate to parent
            parent = self.parent_of(node)
            if parent is not None:
                if parent not in scores:
                    scores[parent] = 0.0
                scores[parent] += alpha * scores[node]
                scores[parent] = min(scores[parent], clip_max)

        return scores

    def propagate_batch(
        self,
        leaf_scores_array: np.ndarray,
        alpha: float = 0.3,
        clip_max: float = 1.0,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Vectorized propagation for a batch of predictions.

        Args:
            leaf_scores_array: (batch, num_leaves)
            alpha, clip_max: same as propagate()

        Returns:
            all_scores: (batch, num_all_skills)
            all_skill_names: ordered list of skill names matching columns
        """
        batch_size = leaf_scores_array.shape[0]
        all_names = self.all_skills
        name_to_idx = {n: i for i, n in enumerate(all_names)}

        all_scores = np.zeros((batch_size, len(all_names)), dtype=np.float32)

        # Fill leaf scores
        for j, leaf in enumerate(self._leaf_names):
            idx = name_to_idx[leaf]
            all_scores[:, idx] = leaf_scores_array[:, j]

        # Propagate in topological order
        for node in nx.topological_sort(self.G):
            parent = self.parent_of(node)
            if parent is not None:
                ni = name_to_idx[node]
                pi = name_to_idx[parent]
                all_scores[:, pi] += alpha * all_scores[:, ni]
                all_scores[:, pi] = np.minimum(all_scores[:, pi], clip_max)

        return all_scores, all_names


# ---------------------------------------------------------------------------
# Utility: create a sample taxonomy JSON
# ---------------------------------------------------------------------------

def create_sample_taxonomy(output_path: Path):
    """Creates a sample skill taxonomy for testing."""
    taxonomy = {
        "Networking": {
            "DNS_Resolution": {},
            "Firewall_Configuration": {},
            "VPN_Setup": {},
            "Network_Connectivity": {},
        },
        "Software": {
            "Installation": {},
            "Patch_Management": {},
            "License_Management": {},
            "Compatibility_Issue": {},
        },
        "Hardware": {
            "Printer_Support": {},
            "Disk_Failure": {},
            "Peripheral_Setup": {},
        },
        "Security": {
            "Password_Reset": {},
            "Access_Control": {},
            "Malware_Remediation": {},
            "Encryption": {},
        },
        "Database": {
            "Query_Optimization": {},
            "Backup_Recovery": {},
            "Schema_Migration": {},
        },
        "Cloud": {
            "AWS_Services": {},
            "Azure_Administration": {},
            "Container_Orchestration": {},
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(taxonomy, f, indent=2)
    return taxonomy
