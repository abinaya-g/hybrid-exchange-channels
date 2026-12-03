"""Diversity and duplicate logging for the channel study (follow-up to PROTOCOL.md).

The loop is the one of chan.run; the only addition is that population diversity and the number of
duplicate individuals are recorded after every iteration. Logging uses no random numbers and does not
touch the state, so a run reproduces the corresponding run of the main campaign exactly (checked in run_div.py).

diversity: root-mean-square distance of the individuals to their centroid, with each dimension scaled by its
range and the result divided by sqrt(D), so that it lies between 0 and about 0.3 for uniform samples.
duplicates: N minus the number of distinct individuals (rows equal after rounding to 1e-10 of the range).
"""
from __future__ import annotations

import numpy as np

from chan import ChannelState
from lakaie.algorithms.mpa import fads_candidates


def _div(X, scale):
    Z = X / scale
    return float(np.sqrt(np.mean(np.sum((Z - Z.mean(axis=0)) ** 2, axis=1)) / X.shape[1]))


def _dup(X, scale):
    Z = np.round(X / scale / 1e-10)
    return int(X.shape[0] - np.unique(Z, axis=0).shape[0])


def run(obj, T, lb, ub, dim, N, rng, arm="none", direction="both", interval=10):
    s = ChannelState(obj, lb, ub, dim, N, rng, arm, direction, interval)
    scale = np.asarray(ub, dtype=float) - np.asarray(lb, dtype=float)
    log = {"divH": [], "divM": [], "dupH": [], "dupM": []}
    for t in range(T):
        s.eval_mpa(obj)
        s.memory_saving()
        CF = s.phase1(obj, rng, t, T)
        s.exchange(t, T)
        s.X_M = fads_candidates(rng, s.X_M, lb, ub, CF)
        log["divH"].append(_div(s.X_H, scale)); log["divM"].append(_div(s.X_M, scale))
        log["dupH"].append(_dup(s.X_H, scale)); log["dupM"].append(_dup(s.X_M, scale))
    best = min(s.bF_H, s.bF_M)
    return {"best": float(best), "stats": s.stats, "log": log}
