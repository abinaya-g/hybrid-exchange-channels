"""Diversity campaign: bidirectional exchange, K = 10, arms none/cand/state/full, a subset of problems.
Usage: python run_div.py [--workers 11] [--runs 30] [--check]
--check re-runs one cell of the main campaign and confirms identical final values (logging must not change a run).
Results: results/div/<problem>/<arm>/rNN.json (summaries only; per-iteration curves are thinned to every 10th iteration).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parent / "results" / "div"
RAW = Path(__file__).resolve().parent / "results" / "raw"
N, BASE_SEED = 30, 20261113
PROBS = [("F1", "cec", 1, 200000), ("F3", "cec", 3, 200000), ("F4", "cec", 4, 200000), ("F5", "cec", 5, 200000),
         ("F6", "cec", 6, 200000), ("F7", "cec", 7, 200000), ("F12", "cec", 12, 200000),
         ("FIR1", "fir", 1, 150000), ("FIR3", "fir", 3, 150000), ("FIR5", "fir", 5, 150000), ("FIR8", "fir", 8, 150000)]
ARMS = [("none", "none"), ("cand", "both_cand_K10"), ("state", "both_state_K10"), ("full", "both_full_K10")]


def work(task):
    pname, kind, pid, maxfe, arm, cname, run = task
    path = OUT / pname / arm / f"r{run:02d}.json"
    if path.exists():
        return pname, arm, run, "skip", 0.0, None
    import numpy as np
    import chan_div
    from lakaie.core import CountedObjective, make_checkpoints
    if kind == "cec":
        from lakaie.benchmarks.cec2022 import CEC2022Problem
        prob, seed_id = CEC2022Problem(pid, 20), pid
    else:
        from fastfir import FastFIRProblem
        prob, seed_id = FastFIRProblem(pid), 100 + pid
    T = (maxfe - 2 * N) // (3 * N)
    obj = CountedObjective(prob, maxfe, make_checkpoints(maxfe, 100))
    rng = np.random.default_rng([BASE_SEED, seed_id, run])
    t0 = time.time()
    out = chan_div.run(obj, T, prob.lb, prob.ub, prob.dim, N, rng, arm, "both", 10)
    lg = out["log"]
    rec = {"problem": pname, "arm": arm, "run": run, "best": out["best"], "fe": obj.fe, "T": T,
           "status": "ok" if obj.fe == 2 * N + 3 * N * T else "fe_mismatch",
           **{k: [v for v in lg[k][::10]] for k in lg}, "seconds": time.time() - t0}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))
    return pname, arm, run, rec["status"], time.time() - t0, rec["best"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        OUT = OUT / "check"      # direct comparison against the main campaign, one run per arm
        for pn, k, pid, mfe in (PROBS[1], PROBS[7]):
            for arm, cname in ARMS:
                r = work((pn, k, pid, mfe, arm, cname, 0))
                new = json.loads((OUT / pn / arm / "r00.json").read_text())["best"]
                src = (RAW if pn.startswith("F") and not pn.startswith("FIR") else RAW.parent / "raw_kaggle_fir") / pn / cname / "r00.json"
                old = json.loads(src.read_text())["best"] if src.exists() else None
                print(pn, arm, "new", new, "main", old, "IDENTICAL" if old is not None and new == old else "DIFFERENT/NA", flush=True)
        sys.exit()
    tasks = [(pn, k, pid, mfe, arm, cn, r) for (pn, k, pid, mfe) in PROBS for (arm, cn) in ARMS for r in range(a.runs)]
    print(len(tasks), "tasks", flush=True)
    t0, done, bad = time.time(), 0, 0
    with Pool(a.workers) as pool:
        for pname, arm, run, status, sec, best in pool.imap_unordered(work, tasks, chunksize=1):
            done += 1
            if status not in ("ok", "skip"):
                bad += 1; print("PROBLEM", pname, arm, run, status, flush=True)
            if done % 50 == 0:
                el = time.time() - t0
                print(f"{done}/{len(tasks)} {el/60:.1f} min eta {(len(tasks)-done)*el/done/60:.1f} min bad={bad}", flush=True)
    print(f"finished {done} in {(time.time()-t0)/60:.1f} min bad={bad}", flush=True)
