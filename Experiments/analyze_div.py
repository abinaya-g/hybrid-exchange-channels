"""Analysis of the diversity campaign. Output: results/analysis_div/summary.csv and the LaTeX table
Manuscript/sections/tab_diversity.tex, plus the figure Manuscript/figures/fig10_diversity.pdf"""
import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "Experiments" / "results" / "div"
OUT = ROOT / "Experiments" / "results" / "analysis_div"
OUT.mkdir(exist_ok=True)
ARMS = ["none", "cand", "state", "full"]
PROBS = ["F1", "F3", "F4", "F5", "F6", "F7", "F12", "FIR1", "FIR3", "FIR5", "FIR8"]


def load(p, a):
    recs = [json.loads(f.read_text()) for f in sorted((D / p / a).glob("r*.json"))]
    assert len(recs) == 30 and all(r["status"] == "ok" for r in recs), (p, a, len(recs))
    return recs


def mean_late(rec, key):          # mean over the second half of the run (thinned log)
    v = np.array(rec[key]); return float(v[len(v) // 2:].mean())


rows, store = [], {}
for p in PROBS:
    rec = {a: load(p, a) for a in ARMS}
    err = {a: np.array([r["best"] for r in rec[a]]) for a in ARMS}
    fl = 1e-8 if p.startswith("F") and not p.startswith("FIR") else 0.0
    le = {a: np.log10(err[a] + (1e-8 if fl else 0)) for a in ARMS}
    for a in ARMS:
        m = {k: np.array([mean_late(r, k) for r in rec[a]]) for k in ("divH", "divM", "dupH", "dupM")}
        store[(p, a)] = m
        row = {"problem": p, "arm": a, "median_dlog10_vs_none": float(np.median(le[a] - le["none"])),
               "divH": m["divH"].mean(), "divM": m["divM"].mean(), "dupH": m["dupH"].mean(), "dupM": m["dupM"].mean()}
        for k in ("divH", "divM", "dupH", "dupM"):
            if a != "none":
                x, y = m[k], store[(p, "none")][k]
                try:
                    row["p_" + k] = float(wilcoxon(x, y).pvalue)
                except ValueError:
                    row["p_" + k] = 1.0
        rows.append(row)
with open(OUT / "summary.csv", "w", newline="") as f:
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("problem", "arm"), k))
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

# ---- table: late-run diversity of both populations per arm, and the error change of the full arm
BS = chr(92)
R = {(r["problem"], r["arm"]): r for r in rows}


def holm(p, key):
    ps = sorted((R[(p, a)]["p_" + key], a) for a in ARMS[1:])
    adj, prev = {}, 0.0
    for i, (pv, a) in enumerate(ps):
        prev = max(prev, min(1.0, pv * (len(ps) - i))); adj[a] = prev
    return adj


L = [BS + "begin{table}[t]", BS + "centering" + BS + "small",
     BS + "caption{Diversity of the two populations (mean over the second half of the run; bidirectional exchange, $K=10$; 30 runs) and the effect of the full arm on error. Diversity is the root-mean-square distance to the centroid, scaled by the search range and multiplied by 100 (higher means more spread out). $^{*}$ Holm-adjusted $p<0.05$ against no exchange within the problem. Duplicates are individuals of the HBA population that coincide with another individual (mean count in the second half of the run, out of 30). The MPA population had practically none.}" + BS + "label{tab:div}",
     BS + "begin{tabular}{lrrrrrrrr}", BS + "toprule",
     "Problem & " + BS + "multicolumn{4}{c}{HBA diversity} & " + BS + "multicolumn{3}{c}{HBA duplicates} & Full vs none" + BS + BS,
     BS + "cmidrule(lr){2-5}" + BS + "cmidrule(lr){6-8}", "& none & cand & state & full & none & cand & full & (" + BS + "(" + BS + "Delta" + BS + "log_{10}" + BS + ") error)" + BS + BS, BS + "midrule"]
for p in PROBS:
    aH, aM = holm(p, "divH"), holm(p, "divM")
    cH = [f"{R[(p, a)]['divH'] * 100:.2f}" + ("$^{*}$" if a != "none" and aH[a] < 0.05 else "") for a in ARMS]
    aD = holm(p, "dupH")
    cM = [f"{R[(p, a)]['dupH']:.1f}" + ("$^{*}$" if a != "none" and aD[a] < 0.05 else "") for a in ("none", "cand", "full")]
    L.append(f"{p} & " + " & ".join(cH) + " & " + " & ".join(cM) + f" & {R[(p, 'full')]['median_dlog10_vs_none']:+.3f}" + BS + BS)
    if p == "F12":
        L.append(BS + "midrule")
L += [BS + "bottomrule", BS + "end{tabular}", BS + "end{table}"]
(ROOT / "Manuscript" / "sections" / "tab_diversity.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
print("max duplicates, H and M:", max(R[k]["dupH"] for k in R), max(R[k]["dupM"] for k in R))
from scipy.stats import spearmanr as _sp
_x = [R[(p, a)]["dupH"] - R[(p, "none")]["dupH"] for p in PROBS for a in ("cand", "full")]
_y = [R[(p, a)]["median_dlog10_vs_none"] for p in PROBS for a in ("cand", "full")]
print("Spearman dupH increase vs error change (cand,full):", _sp(_x, _y))
_c = [(p, a) for p in PROBS if p.startswith("F") and not p.startswith("FIR") for a in ("cand", "full")]
print("CEC only:", _sp([R[k]["dupH"] - R[(k[0], "none")]["dupH"] for k in _c], [R[k]["median_dlog10_vs_none"] for k in _c]))

# ---- figure: diversity trajectories of the HBA population, one panel per problem group
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
COL = {"none": "#555555", "cand": "#2b6cb0", "state": "#4c9a6a", "full": "#c0504d"}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
for ax, p in zip(axs, ("F1", "F5", "FIR5")):
    for a in ARMS:
        curves = np.array([r["divH"] for r in load(p, a)])
        x = np.arange(curves.shape[1]) * 10
        ax.plot(x, curves.mean(axis=0), color=COL[a], label=a, lw=1.2)
    ax.set_title(p, fontsize=9); ax.set_yscale("log"); ax.set_xlabel("iteration")
axs[0].set_ylabel("HBA population diversity"); axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(ROOT / "Manuscript" / "figures" / "fig10_diversity.pdf", bbox_inches="tight")

# ---- numbers for the text: relation between diversity loss and harm across all problem-arm cells
x = np.array([np.log10(R[(p, a)]["divH"] / R[(p, "none")]["divH"]) for p in PROBS for a in ARMS[1:]])
xm = np.array([np.log10(max(R[(p, a)]["divM"], 1e-12) / max(R[(p, "none")]["divM"], 1e-12)) for p in PROBS for a in ARMS[1:]])
y = np.array([R[(p, a)]["median_dlog10_vs_none"] for p in PROBS for a in ARMS[1:]])
from scipy.stats import spearmanr
print("Spearman divH-ratio vs error change:", spearmanr(x, y))
print("Spearman divM-ratio vs error change:", spearmanr(xm, y))
for p in PROBS:
    print(p, {a: (round(R[(p, a)]['divH'] * 100, 2), round(R[(p, a)]['divM'] * 100, 2), round(R[(p, a)]['dupM'], 1), round(R[(p, a)]['median_dlog10_vs_none'], 3)) for a in ARMS})
