"""Third receiver: a SHADE population (success-history memory and external archive) paired with the HBA population.

Same exchange protocol as chan.py (every K iterations each sending component transmits its best solution; the
receiver replaces its worst individual), with the two channels switched independently.  Directions:
  HtoS : HBA sends, SHADE receives      StoH : SHADE sends, HBA receives      both : simultaneous

Receiver HBA (as in chan.py): candidate channel = migrant inserted; state channel = leader (prey) replaced if better.
Receiver SHADE: the state of SHADE is its success-history memory (F, CR) and its external archive.
  candidate channel  = the migrant is inserted into the population (replacing the worst individual);
  state channel      = (a) a copy of the migrant is added to the external archive (used for difference vectors) and
                       (b) the trials of an inserted migrant may update the success-history memory and the archive
                           in the normal way.
  arm none  : nothing
  arm cand  : migrant inserted and flagged 'foreign': until a trial of its own replaces it, its successes do not
              update the memory or the archive
  arm state : migrant not inserted; a copy is added to the archive
  arm full  : migrant inserted, not flagged, and a copy is added to the archive
Evaluations per iteration: N_S + N_H; no evaluation is spent on exchange, so all arms use the same budget.
"""
from __future__ import annotations

import sys
from pathlib import Path

LAKAIE_ROOT = Path(__file__).resolve().parent.parent
if str(LAKAIE_ROOT) not in sys.path:
    sys.path.insert(0, str(LAKAIE_ROOT))

import numpy as np  # noqa: E402

from lakaie.algorithms.hba import hba_move  # noqa: E402
from lakaie.algorithms.hybrid_common import BETA_HBA, C_HBA, intensity_original  # noqa: E402
from lakaie.core import clip  # noqa: E402

ARMS = ("none", "cand", "state", "full")
DIRECTIONS = ("HtoS", "StoH", "both")
H_MEM = 10


def _lehmer(s, w):
    d = float(np.sum(w * s))
    return float(np.sum(w * s * s) / d) if d > 0 else 0.0


class ShadeHBA:
    def __init__(self, obj, lb, ub, dim, N, rng, arm="none", direction="both", interval=10):
        if arm not in ARMS or direction not in DIRECTIONS:
            raise ValueError((arm, direction))
        self.lb, self.ub, self.dim, self.N = lb, ub, dim, N
        self.arm, self.direction, self.K = arm, direction, int(interval)
        self.X_S = rng.random((N, dim)) * (ub - lb) + lb
        self.X_H = clip(rng.random((N, dim)) * (ub - lb) + lb, lb, ub)
        self.F_S, self.F_H = obj(self.X_S), obj(self.X_H)
        k = int(np.argmin(self.F_H)); self.bF_H, self.bP_H = float(self.F_H[k]), self.X_H[k].copy()
        self.M_CR, self.M_F, self.k = np.full(H_MEM, 0.5), np.full(H_MEM, 0.5), 0
        self.A = np.empty((0, dim))
        self.fS, self.fH = np.zeros(N, dtype=bool), np.zeros(N, dtype=bool)
        self.stats = {"n_exch": 0, "better_H": 0, "better_S": 0, "recv_H": 0, "recv_S": 0}

    # ------------------------------------------------------------------ HBA component
    def _lead_H(self):
        idx = np.flatnonzero(~self.fH)
        if idx.size:
            k = idx[int(np.argmin(self.F_H[idx]))]
            if self.F_H[k] < self.bF_H:
                self.bF_H, self.bP_H = float(self.F_H[k]), self.X_H[k].copy()

    def step_hba(self, obj, rng, t, T):
        I = intensity_original(rng, self.X_H, self.bP_H)
        alpha = C_HBA * np.exp(-(t + 1) / T)
        Xn = clip(hba_move(rng, self.X_H, self.bP_H, I, alpha, BETA_HBA), self.lb, self.ub)
        fn = obj(Xn)
        imp = fn < self.F_H
        self.X_H[imp], self.F_H[imp] = Xn[imp], fn[imp]
        self.fH[imp] = False
        self.X_H = clip(self.X_H, self.lb, self.ub)
        self._lead_H()

    # ------------------------------------------------------------------ SHADE component
    def step_shade(self, obj, rng):
        N, D, lb, ub = self.N, self.dim, self.lb, self.ub
        X, fit = self.X_S, self.F_S
        r = rng.integers(0, H_MEM, N)
        CR = np.where(np.isnan(self.M_CR[r]), 0.0, np.clip(rng.normal(np.nan_to_num(self.M_CR[r]), 0.1), 0, 1))
        F = self.M_F[r] + 0.1 * np.tan(np.pi * (rng.random(N) - 0.5))
        while np.any(F <= 0):
            bad = F <= 0
            F[bad] = self.M_F[r[bad]] + 0.1 * np.tan(np.pi * (rng.random(int(bad.sum())) - 0.5))
        F = np.minimum(F, 1.0)
        p = rng.uniform(2.0 / N, 0.2, N)
        n_p = np.maximum(2, np.ceil(p * N).astype(int))
        order = np.argsort(fit, kind="stable")
        pbest = X[order[np.floor(rng.random(N) * n_p).astype(int)]]
        PA = np.vstack([X, self.A]) if len(self.A) else X
        idx = np.arange(N)
        r1 = (idx + 1 + rng.integers(0, N - 1, N)) % N
        r2 = rng.integers(0, len(PA), N)
        while True:
            bad = (r2 == idx) | (r2 == r1)
            if not bad.any():
                break
            r2[bad] = rng.integers(0, len(PA), int(bad.sum()))
        V = X + F[:, None] * (pbest - X) + F[:, None] * (X[r1] - PA[r2])
        V = np.where(V < lb, (lb + X) / 2, V)
        V = np.where(V > ub, (ub + X) / 2, V)
        mask = rng.random((N, D)) <= CR[:, None]
        mask[idx, rng.integers(0, D, N)] = True
        U = np.where(mask, V, X)
        fu = obj(U)
        better = fu < fit
        improved = fu <= fit
        succ = better & ~(self.fS & (self.arm == "cand"))     # foreign migrant's successes do not touch the state
        if succ.any():
            self.A = np.vstack([self.A, X[succ]])
            w = fit[succ] - fu[succ]
            w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / len(w))
            s_cr, s_f = CR[succ], F[succ]
            self.M_CR[self.k] = np.nan if (np.isnan(self.M_CR[self.k]) or s_cr.max() == 0) else _lehmer(s_cr, w)
            self.M_F[self.k] = _lehmer(s_f, w)
            self.k = (self.k + 1) % H_MEM
        self.X_S[improved], self.F_S[improved] = U[improved], fu[improved]
        self.fS[improved] = False
        self._trim_archive(rng)

    def _trim_archive(self, rng):
        if len(self.A) > self.N:
            self.A = self.A[rng.choice(len(self.A), self.N, replace=False)]

    # ------------------------------------------------------------------ exchange
    def _best_S(self):
        idx = np.flatnonzero(~self.fS)
        idx = idx if idx.size else np.arange(self.N)
        k = idx[int(np.argmin(self.F_S[idx]))]
        return self.X_S[k].copy(), float(self.F_S[k])

    def exchange(self, rng, t, T):
        if self.arm == "none" or (t + 1) % self.K != 0 or t >= T - 1:
            return
        sends = []
        if self.direction in ("HtoS", "both"):
            sends.append(("S", self.bP_H.copy(), float(self.bF_H)))
        if self.direction in ("StoH", "both"):
            x, f = self._best_S()
            sends.append(("H", x, f))
        for recv, x, f in sends:
            self._receive(recv, x, f, rng)
        self.stats["n_exch"] += 1

    def _receive(self, recv, x, f, rng):
        insert = self.arm in ("cand", "full")
        state = self.arm in ("state", "full")
        self.stats[f"recv_{recv}"] += 1
        if recv == "H":
            if f < self.bF_H:
                self.stats["better_H"] += 1
            if insert:
                w = int(np.argmax(self.F_H))
                self.X_H[w], self.F_H[w] = x, f
                self.fH[w] = self.arm == "cand"
            if state and f < self.bF_H:
                self.bF_H, self.bP_H = f, x.copy()
        else:
            if f < float(np.min(self.F_S)):
                self.stats["better_S"] += 1
            if insert:
                w = int(np.argmax(self.F_S))
                self.X_S[w], self.F_S[w] = x, f
                self.fS[w] = self.arm == "cand"
            if state:
                self.A = np.vstack([self.A, x[None, :]])
                self._trim_archive(rng)


def run(obj, T, lb, ub, dim, N, rng, arm="none", direction="both", interval=10):
    s = ShadeHBA(obj, lb, ub, dim, N, rng, arm, direction, interval)
    for t in range(T):
        s.step_hba(obj, rng, t, T)
        s.step_shade(obj, rng)
        s.exchange(rng, t, T)
    best = min(s.bF_H, float(np.min(s.F_S)))
    return {"best": float(best), "stats": s.stats}
