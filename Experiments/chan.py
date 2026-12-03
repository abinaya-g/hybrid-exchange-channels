"""Channel study: HBA-MPA backbone (MPHB, no mediator) with a fixed generic exchange whose
candidate channel and receiver-state (leader) channel can be switched independently.

See PROTOCOL.md. The random stream is consumed in exactly the same order as lakaie's
``mphb.run`` so that arm 'none' reproduces it bit for bit.
"""
from __future__ import annotations

import sys
from pathlib import Path

LAKAIE_ROOT = Path(__file__).resolve().parent.parent
if str(LAKAIE_ROOT) not in sys.path:
    sys.path.insert(0, str(LAKAIE_ROOT))

import numpy as np  # noqa: E402

from lakaie.algorithms.hba import hba_move  # noqa: E402
from lakaie.algorithms.hybrid_common import BETA_HBA, C_HBA, HybridState, intensity_original  # noqa: E402
from lakaie.algorithms.mpa import fads_candidates, mpa_move  # noqa: E402
from lakaie.core import clip  # noqa: E402

ARMS = ("none", "cand", "state", "full")
DIRECTIONS = ("HtoM", "MtoH", "both")


class ChannelState(HybridState):
    """HybridState with leader updates that can ignore foreign (migrated) individuals."""

    def __init__(self, obj, lb, ub, dim, N, rng, arm="none", direction="both", interval=10):
        if arm not in ARMS or direction not in DIRECTIONS:
            raise ValueError((arm, direction))
        super().__init__(obj, lb, ub, dim, N, rng)
        self.arm, self.direction, self.K = arm, direction, int(interval)
        self.fH = np.zeros(N, dtype=bool)        # 'foreign' flags, used only in arm 'cand'
        self.fM = np.zeros(N, dtype=bool)
        self.stats = {"n_exch": 0, "better_H": 0, "better_M": 0, "recv_H": 0, "recv_M": 0}

    # ------------------------------------------------------------ leaders
    def _lead_H(self):
        idx = np.flatnonzero(~self.fH)
        if idx.size:
            k = idx[int(np.argmin(self.F_H[idx]))]
            if self.F_H[k] < self.bF_H:
                self.bF_H, self.bP_H = float(self.F_H[k]), self.X_H[k].copy()

    def eval_mpa(self, obj):
        self.X_M = clip(self.X_M, self.lb, self.ub)
        self.F_M = obj(self.X_M)
        idx = np.flatnonzero(~self.fM)
        if idx.size:
            k = idx[int(np.argmin(self.F_M[idx]))]
            if self.F_M[k] < self.bF_M:
                self.bF_M, self.bP_M = float(self.F_M[k]), self.X_M[k].copy()

    def memory_saving(self):
        keep = super().memory_saving()
        self.fM[~keep] = False                    # replaced by the receiver's own candidate
        return keep

    # ------------------------------------------------------------ phase 1
    def phase1(self, obj, rng, prog_t, prog_T):
        """HybridState.phase1 with identical random-number use; only the leader updates differ."""
        t, T = prog_t, max(1.0, prog_T)
        I = intensity_original(rng, self.X_H, self.bP_H)
        alpha = C_HBA * np.exp(-(t + 1) / T)
        elite = np.tile(self.bP_M, (self.N, 1))
        CF = (1 - t / T) ** (2 * t / T)
        Xh_new = clip(hba_move(rng, self.X_H, self.bP_H, I, alpha, BETA_HBA), self.lb, self.ub)
        self.X_M = mpa_move(rng, self.X_M, elite, t, T, CF, phase2_lower_inclusive=True)
        fnew = obj(Xh_new)
        imp = fnew < self.F_H
        self.X_H[imp], self.F_H[imp] = Xh_new[imp], fnew[imp]
        self.fH[imp] = False
        self.X_H = clip(self.X_H, self.lb, self.ub)
        self._lead_H()
        self.eval_mpa(obj)
        self.memory_saving()
        return CF

    # ------------------------------------------------------------ exchange
    def exchange(self, t, T):
        if self.arm == "none" or (t + 1) % self.K != 0 or t >= T - 1:
            return
        sends = []                                # snapshot first: 'both' is simultaneous
        if self.direction in ("HtoM", "both"):
            sends.append(("M", self.bP_H.copy(), float(self.bF_H)))
        if self.direction in ("MtoH", "both"):
            sends.append(("H", self.bP_M.copy(), float(self.bF_M)))
        for recv, x, f in sends:
            self._receive(recv, x, f)
        self.stats["n_exch"] += 1

    def _receive(self, recv, x, f):
        insert = self.arm in ("cand", "full")
        lead = self.arm in ("state", "full")
        self.stats[f"recv_{recv}"] += 1
        if recv == "H":
            if f < self.bF_H:
                self.stats["better_H"] += 1
            if insert:
                w = int(np.argmax(self.F_H))
                self.X_H[w], self.F_H[w] = x, f
                self.fH[w] = self.arm == "cand"
            if lead and f < self.bF_H:
                self.bF_H, self.bP_H = f, x.copy()
        else:
            if f < self.bF_M:
                self.stats["better_M"] += 1
            if insert:
                w = int(np.argmax(self.F_M))
                self.X_M[w], self.F_M[w] = x, f
                self.X_M_old[w], self.fit_old[w] = x.copy(), f      # keep memory consistent
                self.fM[w] = self.arm == "cand"
            if lead and f < self.bF_M:
                self.bF_M, self.bP_M = f, x.copy()


def run(obj, T, lb, ub, dim, N, rng, arm="none", direction="both", interval=10):
    s = ChannelState(obj, lb, ub, dim, N, rng, arm, direction, interval)
    for t in range(T):
        s.eval_mpa(obj)
        s.memory_saving()
        CF = s.phase1(obj, rng, t, T)
        s.exchange(t, T)
        s.X_M = fads_candidates(rng, s.X_M, lb, ub, CF)
    best = min(s.bF_H, s.bF_M)
    return {"best": float(best), "best_x": (s.bP_H if s.bF_H <= s.bF_M else s.bP_M).copy(), "stats": s.stats}
