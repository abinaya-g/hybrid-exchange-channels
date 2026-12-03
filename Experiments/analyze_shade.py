"""Analysis of the third-receiver campaign (SHADE + HBA).
Outputs: results/analysis_shade/*.csv, Manuscript/sections/tab_shade.tex, Manuscript/figures/fig11_shade.pdf
Same rules as the main study: Wilcoxon signed-rank on 30 paired runs of log10(error + 1e-8) (CEC2022) or log10 fitness (FIR),
Holm-corrected within benchmark, direction and arm; practical threshold 0.05 (log10 units); interaction I = full - cand - state + none.
"""
import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "Experiments" / "results" / "shade"
OUT = ROOT / "Experiments" / "results" / "analysis_shade"
OUT.mkdir(exist_ok=True)
DIRS = ("HtoS", "StoH", "both")
ARMS = ("cand", "state", "full")
CEC = [f"F{i}" for i in range(1, 13)]
FIR = [f"FIR{i}" for i in range(1, 9)]
THRESH = 0.05


def vals(p, cfg):
    recs = [json.loads(f.read_text()) for f in sorted((R / p / cfg).glob("r*.json"))]
    assert len(recs) == 30 and all(r["status"] == "ok" for r in recs), (p, cfg, len(recs))
    off = 1e-8 if p in CEC else 0.0
    return np.log10(np.array([r["best"] for r in recs]) + off), recs


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); prev = 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, ps[i] * (m - rank))); adj[i] = prev
    return adj


rows, inter, act = [], [], []
for bench, probs in (("CEC2022", CEC), ("FIR", FIR)):
    base = {p: vals(p, "none")[0] for p in probs}
    for d in DIRS:
        for a in ARMS:
            ps, recs = [], []
            for p in probs:
                x, rr = vals(p, f"{d}_{a}_K10")
                diff = x - base[p]
                try:
                    pv = float(wilcoxon(x, base[p]).pvalue)
                except ValueError:
                    pv = 1.0
                ps.append(pv)
                recs.append((p, float(np.median(diff)), rr))
            adj = holm(np.array(ps))
            for (p, med, rr), pv, pa in zip(recs, ps, adj):
                outc = "none" if pa >= 0.05 else ("benefit" if med < 0 else "harm")
                rows.append({"bench": bench, "direction": d, "arm": a, "problem": p, "median_diff_log10": med, "p": pv, "p_holm": pa,
                             "outcome": outc, "better_S_mean": float(np.mean([r["stats"]["better_S"] for r in rr])),
                             "better_H_mean": float(np.mean([r["stats"]["better_H"] for r in rr])),
                             "n_exch": float(np.mean([r["stats"]["n_exch"] for r in rr]))})
        # interaction
        ps, ims = [], []
        for p in probs:
            Ic = vals(p, f"{d}_full_K10")[0] - vals(p, f"{d}_cand_K10")[0] - vals(p, f"{d}_state_K10")[0] + base[p]
            try:
                pv = float(wilcoxon(Ic).pvalue)
            except ValueError:
                pv = 1.0
            ps.append(pv); ims.append(float(np.median(Ic)))
        adj = holm(np.array(ps))
        for p, im, pa in zip(probs, ims, adj):
            inter.append({"bench": bench, "direction": d, "problem": p, "interaction_median": im, "p_holm": pa})
for name, data in (("contrasts.csv", rows), ("interaction.csv", inter)):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

BS = chr(92)


def cnt(bench, d, a):
    rs = [r for r in rows if r["bench"] == bench and r["direction"] == d and r["arm"] == a]
    b = sum(r["outcome"] == "benefit" for r in rs); h = sum(r["outcome"] == "harm" for r in rs)
    pb = sum(r["outcome"] == "benefit" and abs(r["median_diff_log10"]) >= THRESH for r in rs)
    ph = sum(r["outcome"] == "harm" and abs(r["median_diff_log10"]) >= THRESH for r in rs)
    return b, len(rs) - b - h, h, pb, ph


lab = {"HtoS": "HBA" + BS + "(" + BS + "to" + BS + ")SHADE", "StoH": "SHADE" + BS + "(" + BS + "to" + BS + ")HBA", "both": "both"}
L = [BS + "begin{table}[t]", BS + "centering" + BS + "small",
     BS + "caption{Third receiver (SHADE with HBA, $K=10$): outcome of each channel arm against no exchange, in the format of Table~" + BS + "ref{tab:counts}. Cells give the number of problems with a significant benefit / no significant difference / a significant harm (Holm-corrected within benchmark, direction and arm); brackets give how many of the significant benefits and harms have an effect of at least $0.05$ in $" + BS + "log_{10}$ error.}" + BS + "label{tab:shade}",
     BS + "begin{tabular}{llccc}", BS + "toprule", "Benchmark & Direction & Candidate only & State only & Full" + BS + BS, BS + "midrule"]
for bench, n in (("CEC2022", 12), ("FIR", 8)):
    first = True
    for d in DIRS:
        cells = []
        for a in ARMS:
            b, nn, h, pb, ph = cnt(bench, d, a)
            cells.append(f"{b} / {nn} / {h} [{pb}" + BS + ",/" + BS + f",{ph}]")
        L.append((f"{bench} ({n})" if first else "") + f" & {lab[d]} & " + " & ".join(cells) + BS + BS)
        first = False
L += [BS + "bottomrule", BS + "end{tabular}", BS + "end{table}"]
(ROOT / "Manuscript" / "sections" / "tab_shade.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

# ---- figure: median change in log10 error, per problem and arm, two receivers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
probs = CEC + FIR
fig, axs = plt.subplots(1, 2, figsize=(6.6, 5.6), sharey=True)
for ax, d, title in zip(axs, ("HtoS", "StoH"), ("SHADE receives", "HBA receives")):
    M = np.zeros((len(probs), 3)); S = np.zeros_like(M, dtype=bool)
    for r in rows:
        if r["direction"] == d:
            i, j = probs.index(r["problem"]), ARMS.index(r["arm"])
            M[i, j], S[i, j] = r["median_diff_log10"], r["outcome"] != "none"
    Mc = np.clip(M, -0.6, 0.6)
    im = ax.imshow(Mc, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    for i in range(len(probs)):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:+.2f}" + ("*" if S[i, j] else ""), ha="center", va="center", fontsize=6.3,
                    color="white" if abs(Mc[i, j]) > 0.4 else "black")
    ax.set_xticks(range(3)); ax.set_xticklabels(["cand", "state", "full"]); ax.xaxis.tick_top()
    ax.set_title(title, fontsize=9, pad=22); ax.axhline(11.5, color="black", lw=1.4)
axs[0].set_yticks(range(len(probs))); axs[0].set_yticklabels(probs, fontsize=7)
fig.colorbar(im, ax=axs, orientation="horizontal", location="bottom", fraction=0.04, pad=0.04,
             label="median change in log10 error (blue = better than no exchange)")
fig.savefig(ROOT / "Manuscript" / "figures" / "fig11_shade.pdf", bbox_inches="tight")

# ---- numbers for the text
print("counts (benefit/none/harm [practical benefit/harm]):")
for bench in ("CEC2022", "FIR"):
    for d in DIRS:
        print(bench, d, {a: cnt(bench, d, a) for a in ARMS})
for bench in ("CEC2022", "FIR"):
    for d in DIRS:
        ii = [r for r in inter if r["bench"] == bench and r["direction"] == d]
        print(bench, d, "interaction negative:", sum(r["interaction_median"] < 0 for r in ii), "of", len(ii),
              "holm-sig:", sum(r["p_holm"] < 0.05 for r in ii))
act = [r for r in rows if r["direction"] == "HtoS" and r["arm"] == "state"]
print("HtoS state: mean exchanges", np.mean([r["n_exch"] for r in act]), "mean times HBA best beat SHADE best",
      np.mean([r["better_S_mean"] for r in act]))
act = [r for r in rows if r["direction"] == "StoH" and r["arm"] == "state"]
print("StoH state: mean exchanges", np.mean([r["n_exch"] for r in act]), "mean times SHADE best beat HBA leader",
      np.mean([r["better_H_mean"] for r in act]))
