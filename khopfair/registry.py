"""Name -> model lookup shared by every experiment script."""

from __future__ import annotations

from .baselines import FAIRNESS_BASELINES
from .moral import MORALPredictor
from .predictors import BASE_PREDICTORS, EmbeddingPredictor
from .splits import Split

MODELS: dict[str, type[EmbeddingPredictor]] = {
    **BASE_PREDICTORS,
    **FAIRNESS_BASELINES,
    "MORAL": MORALPredictor,
}


def build(name: str, split: Split, seed: int | None = None) -> EmbeddingPredictor:
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}")
    return MODELS[name](split, seed=split.seed if seed is None else seed)
