"""Fusion v0 (DESIGN.md §2.4): weighted product of experts with hand-set weights.

    log P(c) = log prior(c) + sum_i w_i * log P_i(c) + const

Each clue is a "vote" P_i over countries. Multiplying votes (adding logs) means a country
must be plausible under *every* clue to win; a weight w_i < 1 softens a clue we trust less.
An image with no clues falls back to the prior alone. Weights are tuned in step 1e; this file
only defines the formula.
"""

import numpy as np

EPS = 1e-6  # floor so a clue saying "0% for France" can't veto France outright


def fuse(clues, weights: dict[str, float] | None = None, log_prior: np.ndarray | None = None) -> np.ndarray:
    """Combine Clues into one distribution. weights: clue type -> w (default 1)."""
    weights = weights or {}
    clues = [c for c in clues if c.probs is not None]  # detector boxes carry no country vote
    logp = np.zeros_like(clues[0].probs) if clues else None
    if log_prior is not None:
        logp = log_prior.copy()
    for c in clues:
        logp = logp + weights.get(c.type, 1.0) * np.log(c.probs + EPS)
    logp -= logp.max()  # softmax, shifted for numerical safety
    p = np.exp(logp)
    return p / p.sum()
