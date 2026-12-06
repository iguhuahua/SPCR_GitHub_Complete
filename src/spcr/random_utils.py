from __future__ import annotations

from typing import List, Tuple

import numpy as np
from numpy.random import Generator, SeedSequence, default_rng

from .config import ExperimentConfig


def spawn_trial_rngs(seed: int) -> Tuple[Generator, Generator, Generator, Generator]:
    children = SeedSequence(seed).spawn(4)
    return tuple(default_rng(child) for child in children)  # type: ignore[return-value]


def parse_explicit_seed_list(text: str) -> List[int]:
    if not text.strip():
        return []
    seeds: List[int] = []
    for token in text.replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value < 0:
            raise ValueError("随机种子必须非负。")
        seeds.append(value)
    if len(set(seeds)) != len(seeds):
        raise ValueError("seed_list中存在重复随机种子。")
    return seeds


def generate_experiment_seeds(config: ExperimentConfig) -> List[int]:
    explicit = parse_explicit_seed_list(config.seed_list)
    if explicit:
        return explicit
    if config.seed_count < 1:
        raise ValueError("seed_count必须至少为1。")
    if config.seed_mode == "sequential":
        return list(range(config.seed_start, config.seed_start + config.seed_count))
    if config.seed_mode == "system":
        rng = default_rng()
    elif config.seed_mode == "random":
        rng = default_rng(config.master_seed)
    else:
        raise ValueError("未知seed_mode。")
    upper = np.iinfo(np.int32).max
    return [int(v) for v in rng.choice(upper, size=config.seed_count, replace=False)]
