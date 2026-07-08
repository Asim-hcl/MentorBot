"""
Central configuration for the Ticket-to-Skill Mapping System.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Paths:
    root: Path = Path(__file__).resolve().parent.parent
    data_raw: Path = field(init=False)
    data_processed: Path = field(init=False)
    skill_taxonomy: Path = field(init=False)
    checkpoints: Path = field(init=False)

    def __post_init__(self):
        self.data_raw = self.root / "data" / "raw"
        self.data_processed = self.root / "data" / "processed"
        self.skill_taxonomy = self.root / "data" / "skill_taxonomy.json"
        self.checkpoints = self.root / "checkpoints"
        # ensure dirs exist
        for d in [self.data_raw, self.data_processed, self.checkpoints]:
            d.mkdir(parents=True, exist_ok=True)


@dataclass
class EncoderConfig:
    model_name: str = "sentence-transformers/all-mpnet-base-v2"
    max_seq_length: int = 256
    embedding_dim: int = 768          # hidden dim for mpnet-base-v2
    freeze_layers: int = 0            # fine-tune all layers
    dropout: float = 0.1


@dataclass
class ClassifierConfig:
    hidden_dim: int = 256
    num_skills: int = 0               # set at runtime from taxonomy
    dropout: float = 0.3


@dataclass
class TrainingConfig:
    seed: int = 42
    epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    val_split: float = 0.1
    test_split: float = 0.1
    pos_weight_factor: float = 1.0    # multiplier on auto-computed pos_weight
    device: str = "cuda"              # "cuda" or "cpu"
    fp16: bool = True


@dataclass
class ActiveLearningConfig:
    batch_size_B: int = 50            # tickets per AL round
    max_rounds: int = 20
    uncertainty_threshold: float = 0.6  # above = "model confused"
    stopping_f1_delta: float = 0.005    # stop if macro-F1 improves < this


@dataclass
class GraphConfig:
    alpha: float = 0.3                # upward propagation weight
    clip_max: float = 1.0


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    active_learning: ActiveLearningConfig = field(default_factory=ActiveLearningConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
