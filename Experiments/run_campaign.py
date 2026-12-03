"""Campaign runner (PROTOCOL.md). Resumable: existing run files are skipped, never overwritten.

Usage: python run_campaign.py [--workers 11] [--runs 30] [--only F1,FIR2] [--limit-configs primary|secondary|all]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"          # before numpy is imported anywhere; spawned workers inherit this
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path(__file__).resolve().parent / "results" / "raw"
N = 30
BASE_SEED = 20261113


def configs(which):
    cfgs = [("none", "none", "both", 10)]   # direction unused when arm == none
    if which in ("primary", "all"):
        for d in ("HtoM", "MtoH", "both"):
            for a in ("cand", "state", "full"):
                cfgs.append((f"{d}_{a}_K10", a, d, 10))
    if which in ("secondary", "all"):
        for k in (2, 50):
            for a in ("cand", "state", "full"):
                cfgs.append((f"both_{a}_K{k}", a, "both", k))
    return cfgs


def problems():
    probs = [(f"F{i}", "cec", i, 200000) for i in range(1, 13)]
    probs += [(f"FIR{i}", "fir", i, 150000) for i in range(1, 9)]
    return probs


def work(task):
    pname, kind, pid, maxfe, cname, arm, direction, K, run, outdir = task
    path = Path(outdir) / pname / cname / f"r{run:02d}.json"
    if path.exists():
        return pname, cname, run, "skip", 0.0
    import numpy as np
    import chan
    from lakaie.core import CountedObjective, make_checkpoints
    if kind == "cec":
        from lakaie.benchmarks.cec2022 import CEC2022Problem
        prob = CEC2022Problem(pid, 20)
        seed_id = pid
    else:
        from fastfir import FastFIRProblem   # deviation D1: equivalent to the FFT objective to 5e-15
        prob = FastFIRProblem(pid)
        seed_id = 100 + pid
    T = (maxfe - 2 * N) // (3 * N)
    obj = CountedObjective(prob, maxfe, make_checkpoints(maxfe, 100))
    rng = np.random.default_rng([BASE_SEED, seed_id, run])
    t0 = time.time()
    try:
        out = chan.run(obj, T, prob.lb, prob.ub, prob.dim, N, rng, arm, direction, K)
        status = "ok" if obj.fe == 2 * N + 3 * N * T else f"fe_mismatch_{obj.fe}"
        rec = {"problem": pname, "config": cname, "run": run, "best": out["best"], "obj_best": obj.best,
               "fe": obj.fe, "T": T, "stats": out["stats"], "curve": [float(v) for v in obj.curve],
               "seconds": time.time() - t0, "status": status}
    except Exception as e:                                   # a failed run is recorded, not hidden
        rec = {"problem": pname, "config": cname, "run": run, "status": f"error: {e!r}"}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    tmp.replace(path)
    return pname, cname, run, rec["status"], time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--only", default="")
    ap.add_argument("--limit-configs", default="all")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.out:
        OUT = Path(a.out)
    only = set(filter(None, a.only.split(",")))
    tasks = [(pn, k, pid, mfe, cn, arm, d, K, r)
             for (pn, k, pid, mfe) in problems() if not only or pn in only
             for (cn, arm, d, K) in configs(a.limit_configs)
             for r in range(a.runs)]
    tasks = [t + (str(OUT),) for t in tasks]
    print(f"{len(tasks)} tasks, {a.workers} workers", flush=True)
    t0, done, bad = time.time(), 0, 0
    with Pool(a.workers) as pool:
        for pname, cname, run, status, sec in pool.imap_unordered(work, tasks, chunksize=1):
            done += 1
            if status not in ("ok", "skip"):
                bad += 1
                print("PROBLEM", pname, cname, run, status, flush=True)
            if done % 100 == 0:
                el = time.time() - t0
                print(f"{done}/{len(tasks)} done, {el/60:.1f} min, eta {(len(tasks)-done)*el/done/60:.1f} min, bad={bad}", flush=True)
    print(f"finished {done} tasks in {(time.time()-t0)/60:.1f} min, bad={bad}", flush=True)
