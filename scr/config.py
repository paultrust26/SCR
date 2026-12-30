"""Loads the YAML configuration and exposes the repair and probe settings as dataclasses."""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).parent / "configs" / "scr.yaml"


def load_config(path=None):
    with open(path or DEFAULT_PATH) as f:
        return yaml.safe_load(f)


def _from(cls, section, overrides):
    values = {**load_config()[section], **overrides}
    names = {f.name for f in fields(cls)}
    unknown = set(values) - names
    if unknown:
        raise TypeError(f"unknown {section} settings: {sorted(unknown)}")
    return cls(**values)


@dataclass
class RepairConfig:
    rank: int
    power_iterations: int
    alpha: float
    eps: float
    init_batches: int
    batch_size: int
    steps: int
    lr: float
    tau: float
    lam: float
    targets: tuple

    def __post_init__(self):
        self.targets = tuple(self.targets)

    @classmethod
    def default(cls, **overrides):
        return _from(cls, "repair", overrides)


@dataclass
class ProbeConfig:
    max_pairs: int
    temperature: float
    top_p: float
    min_words: int
    question_tokens: int
    answer_tokens: int
    batch: int
    max_candidates: int

    @classmethod
    def default(cls, **overrides):
        return _from(cls, "probes", overrides)
