"""Pre-registered checks (PROTOCOL.md). Run before the campaign."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import chan
from lakaie.core import CountedObjective
from lakaie.algorithms import mphb
from lakaie.benchmarks.cec2022 import CEC2022Problem
from lakaie.benchmarks.fir import FIRProblem

N = 30


def horizon(maxfe):
    return (maxfe - 2 * N) // (3 * N)


def go(prob, maxfe, seed, arm, direction="both", K=10, T=None):
    T = T or horizon(maxfe)
    obj = CountedObjective(prob, maxfe)
    out = chan.run(obj, T, prob.lb, prob.ub, prob.dim, N, np.random.default_rng(seed), arm, direction, K)
    return out, obj


# 1. 'none' is bit-identical to mphb.run
for prob, maxfe in ((CEC2022Problem(1, 20), 20000), (CEC2022Problem(4, 20), 20000), (FIRProblem(2), 15000)):
    for seed in (1, 2, 3):
        T = horizon(maxfe)
        o1 = CountedObjective(prob, maxfe)
        ref = mphb.run(o1, T, prob.lb, prob.ub, prob.dim, N, np.random.default_rng(seed))
        out, o2 = go(prob, maxfe, seed, "none")
        assert out["best"] == ref["best"], (prob.name, seed, out["best"], ref["best"])
        assert o1.fe == o2.fe == 2 * N + 3 * N * T
print("check 1 passed: 'none' arm is bit-identical to mphb.run")

# 2. identical FE count in every arm and direction
prob, maxfe = CEC2022Problem(5, 20), 20000
T = horizon(maxfe)
for arm in chan.ARMS:
    for d in chan.DIRECTIONS:
        out, o = go(prob, maxfe, 7, arm, d, K=10)
        assert o.fe == 2 * N + 3 * N * T, (arm, d, o.fe)
        assert out["best"] >= o.best - 1e-9      # the leaders never claim better than anything evaluated
print("check 2 passed: every arm uses exactly 2N+3NT evaluations")

# 3. channel-level unit checks, on a hand-built state
prob = CEC2022Problem(1, 20)
rng = np.random.default_rng(5)
for arm in ("cand", "state", "full"):
    obj = CountedObjective(prob, None)
    s = chan.ChannelState(obj, prob.lb, prob.ub, prob.dim, N, rng, arm, "HtoM", 1)
    xdon, fdon = np.zeros(prob.dim), 1.0                       # an excellent donor solution
    s.bF_H, s.bP_H = fdon, xdon.copy()
    pop_before, lead_before = s.X_M.copy(), s.bP_M.copy()
    worst = int(np.argmax(s.F_M)); bF_before = s.bF_M
    s.exchange(0, 100)
    inserted = np.array_equal(s.X_M[worst], xdon)
    pop_changed = not np.array_equal(s.X_M, pop_before)
    lead_is_donor = np.array_equal(s.bP_M, xdon)
    lead_unchanged = np.array_equal(s.bP_M, lead_before)
    if arm == "cand":
        assert inserted and lead_unchanged and s.fM[worst] and s.bF_M == bF_before
        # a foreign individual cannot become leader through eval_mpa
        s.F_M = np.where(np.arange(N) == worst, -1.0, s.F_M)
    if arm == "state":
        assert (not pop_changed) and lead_is_donor and s.bF_M == fdon and not s.fM.any()
    if arm == "full":
        assert inserted and lead_is_donor and s.bF_M == fdon and not s.fM[worst]
        assert s.fit_old[worst] == fdon and np.array_equal(s.X_M_old[worst], xdon)
    print(f"  arm {arm}: inserted={inserted} pop_changed={pop_changed} leader=donor:{lead_is_donor} ok")
# foreign individual is excluded from leadership in eval_mpa
obj = CountedObjective(lambda X: np.sum(X ** 2, axis=1), None)
s = chan.ChannelState(obj, prob.lb, prob.ub, prob.dim, N, np.random.default_rng(9), "cand", "HtoM", 1)
lead_f = s.bF_M
s.X_M[0] = 0.0; s.fM[0] = True                                  # a perfect foreign individual
s.eval_mpa(obj)
assert s.F_M[0] == 0.0 and s.bF_M == lead_f, "foreign individual must not become leader"
s.fM[0] = False; s.eval_mpa(obj)
assert s.bF_M == 0.0
print("check 3 passed: channel unit checks")
print("ALL PRE-REGISTERED CHECKS PASSED")
