"""Checks for chan_shade (run before the campaign): budget, arm behaviour, determinism, speed."""
from pathlib import Path
import sys, time
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import chan_shade as cs
from lakaie.core import CountedObjective
from lakaie.benchmarks.cec2022 import CEC2022Problem

N = 30
prob = CEC2022Problem(1, 20)


def mk(maxfe):
    return CountedObjective(prob, maxfe, None)


# 1. budget identical for all arms and directions; determinism
maxfe = 20 * 2 * N + 2 * N          # T = 20 iterations (exchange at t=9 and t=19 is skipped as the last)
T = (maxfe - 2 * N) // (2 * N)
res = {}
for arm in cs.ARMS:
    for d in cs.DIRECTIONS:
        o = mk(maxfe)
        out = cs.run(o, T, prob.lb, prob.ub, prob.dim, N, np.random.default_rng(5), arm, d, 5)
        o2 = mk(maxfe)
        out2 = cs.run(o2, T, prob.lb, prob.ub, prob.dim, N, np.random.default_rng(5), arm, d, 5)
        assert o.fe == 2 * N + 2 * N * T == maxfe, (arm, d, o.fe)
        assert out["best"] == out2["best"], "not deterministic"
        res[(arm, d)] = out
print("budget and determinism: ok;", len(res), "cases")

# 2. 'none' with different directions/K is identical (no exchange at all)
assert len({res[("none", d)]["best"] for d in cs.DIRECTIONS}) == 1
print("none arm independent of direction: ok")

# 3. unit checks of the arms on a hand-made state
rng = np.random.default_rng(1)
for arm in ("cand", "state", "full"):
    s = cs.ShadeHBA(mk(10**6), prob.lb, prob.ub, prob.dim, N, rng, arm, "HtoS", 10)
    s.bF_H, s.bP_H = -1.0, np.zeros(prob.dim)            # a donor that beats everything
    pop0, A0, fit0 = s.X_S.copy(), len(s.A), s.F_S.copy()
    s._receive("S", s.bP_H.copy(), s.bF_H, rng)
    in_pop = np.any(np.all(s.X_S == s.bP_H, axis=1))
    in_arch = len(s.A) == A0 + 1 and np.all(s.A[-1] == s.bP_H)
    flagged = bool(s.fS.any())
    exp = {"cand": (True, False, True), "state": (False, True, False), "full": (True, True, False)}[arm]
    assert (in_pop, in_arch, flagged) == exp, (arm, in_pop, in_arch, flagged)
print("arm behaviour (population / archive / foreign flag): ok")

# 4. foreign migrant does not update memory in 'cand'
s = cs.ShadeHBA(mk(10**6), prob.lb, prob.ub, prob.dim, N, rng, "cand", "HtoS", 10)
s.fS[:] = True                                         # every individual foreign -> no success may touch the state
M0, A0 = s.M_F.copy(), len(s.A)
s.step_shade(s.__dict__.get("obj", mk(10**6)), rng) if False else None
o = mk(10**6)
s.step_shade(o, rng)
assert np.all(s.M_F == M0) and len(s.A) == A0, "state touched"
print("foreign flag blocks memory and archive updates: ok (flags cleared where a trial replaced the individual:",
      int((~s.fS).sum()), ")")

# 5. speed
for name, maxfe in (("CEC F1 200000", 200000),):
    t0 = time.time()
    T = (maxfe - 2 * N) // (2 * N)
    out = cs.run(mk(maxfe), T, prob.lb, prob.ub, prob.dim, N, np.random.default_rng(2), "full", "both", 10)
    print(name, "one run", round(time.time() - t0, 1), "s; best", out["best"], out["stats"])
