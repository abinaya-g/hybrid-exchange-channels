"""Analysis exactly as pre-registered in PROTOCOL.md. Usage: python analyze.py [--require-complete]"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "analysis"
RUNS = 30
rng = np.random.default_rng(20261113)
PROBS_CEC = [f"F{i}" for i in range(1, 13)]
PROBS_FIR = [f"FIR{i}" for i in range(1, 9)]
ARMS = ("cand", "state", "full")


def load():
    data, extra, bad = {}, {}, []
    for f in RAW.glob("*/*/*.json"):
        r = json.loads(f.read_text())
        if r.get("status") != "ok":
            bad.append((str(f), r.get("status")))
            continue
        data.setdefault((r["problem"], r["config"]), {})[r["run"]] = r["best"]
        extra.setdefault((r["problem"], r["config"]), {})[r["run"]] = r["stats"]
    return data, extra, bad


def transform(problem, v):
    v = np.asarray(v, dtype=float)
    return np.log10(np.maximum(v, 0.0) + 1e-8) if problem.startswith("F") and not problem.startswith("FIR") \
        else np.log10(np.maximum(v, 1e-300))


def holm(p):
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def boot_ci(d, n=10000):
    d = np.asarray(d)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = np.median(d[idx], axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wilcoxon_p(d):
    d = np.asarray(d)
    if np.allclose(d, 0):
        return 1.0
    try:
        return float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto").pvalue)
    except ValueError:
        return 1.0


def arr(data, p, c):
    runs = data.get((p, c), {})
    if len(runs) < RUNS:
        return None
    return np.array([runs[i] for i in range(RUNS)])


def main(require_complete):
    OUT.mkdir(parents=True, exist_ok=True)
    data, extra, bad = load()
    if bad:
        print("NON-OK RUNS:", len(bad), bad[:5])
    configs = sorted({c for (_, c) in data})
    dirs_k = sorted({(c.split("_")[0], c.split("_")[-1]) for c in configs if c != "none"})
    rows, inter_rows = [], []
    for bench, probs in (("CEC2022", PROBS_CEC), ("FIR", PROBS_FIR)):
        for d, K in dirs_k:
            for arm in ARMS:
                cfg = f"{d}_{arm}_{K}"
                recs = []
                for p in probs:
                    a, n = arr(data, p, cfg), arr(data, p, "none")
                    if a is None or n is None:
                        continue
                    ya, yn = transform(p, a), transform(p, n)
                    diff = ya - yn                      # negative = better than no exchange
                    lo, hi = boot_ci(diff)
                    recs.append({"bench": bench, "problem": p, "direction": d, "K": K, "arm": arm,
                                 "median_none": float(np.median(n)), "median_arm": float(np.median(a)),
                                 "median_diff_log10": float(np.median(diff)), "ci_lo": lo, "ci_hi": hi,
                                 "p": wilcoxon_p(diff), "share_runs_worse": float(np.mean(diff > 0))})
                if recs:
                    adj = holm([r["p"] for r in recs])
                    for r, q in zip(recs, adj):
                        r["p_holm"] = float(q)
                        sig = q < 0.05
                        r["outcome"] = ("harm" if r["median_diff_log10"] > 0 else "benefit") if sig else "none"
                    rows += recs
            # interaction
            recs = []
            for p in probs:
                ys = {a: arr(data, p, f"{d}_{a}_{K}") for a in ARMS}
                n = arr(data, p, "none")
                if n is None or any(v is None for v in ys.values()):
                    continue
                yn = transform(p, n)
                I = (transform(p, ys["full"]) - yn) - (transform(p, ys["cand"]) - yn) - (transform(p, ys["state"]) - yn)
                lo, hi = boot_ci(I)
                recs.append({"bench": bench, "problem": p, "direction": d, "K": K,
                             "interaction_median": float(np.median(I)), "ci_lo": lo, "ci_hi": hi, "p": wilcoxon_p(I)})
            if recs:
                adj = holm([r["p"] for r in recs])
                for r, q in zip(recs, adj):
                    r["p_holm"] = float(q)
                inter_rows += recs
    def write(name, rs):
        if not rs:
            return
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
            w.writeheader()
            w.writerows(rs)
    write("per_problem_contrasts.csv", rows)
    write("per_problem_interaction.csv", inter_rows)

    # summary by benchmark x direction x K x arm
    summ = []
    keyf = lambda r: (r["bench"], r["direction"], r["K"], r["arm"])
    grp = defaultdict(list)
    for r in rows:
        grp[keyf(r)].append(r)
    for k, rs in sorted(grp.items()):
        c = defaultdict(int)
        for r in rs:
            c[r["outcome"]] += 1
        summ.append({"bench": k[0], "direction": k[1], "K": k[2], "arm": k[3], "n_problems": len(rs),
                     "benefit": c["benefit"], "no_difference": c["none"], "harm": c["harm"],
                     "median_effect_log10": float(np.median([r["median_diff_log10"] for r in rs])),
                     "mean_share_runs_worse": float(np.mean([r["share_runs_worse"] for r in rs]))})
    write("summary_contrasts.csv", summ)
    isumm = []
    ig = defaultdict(list)
    for r in inter_rows:
        ig[(r["bench"], r["direction"], r["K"])].append(r)
    for k, rs in sorted(ig.items()):
        isumm.append({"bench": k[0], "direction": k[1], "K": k[2], "n_problems": len(rs),
                      "median_interaction": float(np.median([r["interaction_median"] for r in rs])),
                      "n_significant_holm": int(sum(r["p_holm"] < 0.05 for r in rs))})
    write("summary_interaction.csv", isumm)

    # channel activity
    act = defaultdict(lambda: defaultdict(float))
    for (p, c), runs in extra.items():
        if c == "none":
            continue
        for st in runs.values():
            for rcv in ("H", "M"):
                act[c][f"recv_{rcv}"] += st[f"recv_{rcv}"]
                act[c][f"better_{rcv}"] += st[f"better_{rcv}"]
    arows = []
    for c, a in sorted(act.items()):
        arows.append({"config": c, "exchanges_to_HBA": int(a["recv_H"]), "share_better_than_HBA_leader":
                      a["better_H"] / a["recv_H"] if a["recv_H"] else "", "exchanges_to_MPA": int(a["recv_M"]),
                      "share_better_than_MPA_leader": a["better_M"] / a["recv_M"] if a["recv_M"] else ""})
    write("channel_activity.csv", arows)

    # Friedman across problems (summary only)
    frows = []
    for bench, probs in (("CEC2022", PROBS_CEC), ("FIR", PROBS_FIR)):
        for d, K in dirs_k:
            mat = []
            for p in probs:
                cols = [arr(data, p, "none")] + [arr(data, p, f"{d}_{a}_{K}") for a in ARMS]
                if any(c is None for c in cols):
                    mat = None
                    break
                mat.append([float(np.median(transform(p, c))) for c in cols])
            if mat and len(mat) >= 3:
                m = np.array(mat)
                chi, pv = stats.friedmanchisquare(*m.T)
                ranks = stats.rankdata(m, axis=1).mean(axis=0)
                frows.append({"bench": bench, "direction": d, "K": K, "chi2": float(chi), "p": float(pv),
                              "mean_rank_none": ranks[0], "mean_rank_cand": ranks[1],
                              "mean_rank_state": ranks[2], "mean_rank_full": ranks[3]})
    write("friedman.csv", frows)
    n_cfg = len({k for k in data})
    complete = sum(1 for k, v in data.items() if len(v) >= RUNS)
    print(f"cells with 30 runs: {complete}/{n_cfg}; contrasts: {len(rows)}; interactions: {len(inter_rows)}")
    if require_complete and complete != n_cfg:
        sys.exit("incomplete campaign")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-complete", action="store_true")
    ap.add_argument("--raw", default="", help="folder with run JSONs (default results/raw)")
    ap.add_argument("--out", default="", help="folder for tables (default results/analysis)")
    a = ap.parse_args()
    if a.raw:
        RAW = Path(a.raw)
    if a.out:
        OUT = Path(a.out)
    main(a.require_complete)
