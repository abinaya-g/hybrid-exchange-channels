"""Figures of the review. Counts for Figs 1, 3 and 4 are the ones printed in the manuscript tables;
Figs 5 and 6 are read from the analysis CSVs.  Output: ../Manuscript/figures/*.pdf"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

R = Path(__file__).resolve().parent / "results"
OUT = Path(__file__).resolve().parent.parent / "Manuscript" / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, GREEN, RED = "#2b6cb0", "#dd8452", "#9a9a9a", "#4c9a6a", "#c0504d"


def box(ax, x, y, w, h, text, fc="#f3f3f3", ec="#444444", fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, p, q, color="#444444", style="-|>", lw=1.2, cs="arc3"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10, color=color, lw=lw, connectionstyle=cs))


# ---------------- Fig 1: PRISMA flow ----------------
fig, ax = plt.subplots(figsize=(6.2, 6.2))
ax.set_xlim(0, 10); ax.set_ylim(0, 12); ax.axis("off")
box(ax, 0.6, 10.3, 3.4, 1.2, "Scopus\nn = 656", "#e8f0fa")
box(ax, 5.0, 10.3, 3.4, 1.2, "IEEE Xplore\nn = 307", "#e8f0fa")
MW, MX, SX, SW = 5.2, 0.5, 6.6, 3.1
box(ax, MX, 8.4, MW, 1.2, "Records identified: 963\nDuplicates removed: 111")
box(ax, MX, 6.5, MW, 1.2, "Records screened on title\nand abstract: 852")
box(ax, SX, 6.5, SW, 1.2, "Excluded\nn = 368", "#fbeaea", fs=8)
box(ax, MX, 4.6, MW, 1.2, "Records sent to detailed\nchecking: 484")
box(ax, SX, 4.6, SW, 1.2, "Not coded\nn = 361", "#fbeaea", fs=8)
box(ax, MX, 2.7, MW, 1.2, "Records coded: 123")
box(ax, SX, 2.7, SW, 1.2, "Out of scope\n(E2, E4)\nn = 9", "#fbeaea", fs=8)
box(ax, MX, 0.8, MW, 1.2, "Studies in the review\nn = 114", "#e6f3ea", bold=True)
cx = MX + MW / 2
arrow(ax, (2.3, 10.3), (cx - 0.8, 9.6)); arrow(ax, (6.7, 10.3), (cx + 0.8, 9.6))
for y0, y1 in ((8.4, 7.7), (6.5, 5.8), (4.6, 3.9), (2.7, 2.0)):
    arrow(ax, (cx, y0), (cx, y1))
for y in (7.1, 5.2, 3.3):
    arrow(ax, (MX + MW, y), (SX, y))
fig.savefig(OUT / "fig1_prisma.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 2: channel schematic ----------------
fig, ax = plt.subplots(figsize=(6.8, 3.4))
ax.set_xlim(0, 14); ax.set_ylim(0, 7); ax.axis("off")
box(ax, 0.2, 2.4, 3.0, 2.4, "Sender $j$\npopulation $P_j$\nstate $S_j$", "#e8f0fa", bold=True)
box(ax, 4.2, 2.9, 2.4, 1.4, "payload", "#f3f3f3")
arrow(ax, (3.2, 3.6), (4.2, 3.6))
box(ax, 9.0, 0.3, 4.8, 6.4, "", "#fdf3e6")
ax.text(11.4, 6.25, "Receiver $i$", ha="center", fontweight="bold")
box(ax, 9.5, 3.9, 3.8, 1.6, "population $P_i$", "#ffffff")
box(ax, 9.5, 0.7, 3.8, 2.0, "adaptive state $S_i$\n(leader, memory, archive,\nstep size, velocity)", "#ffffff", fs=8)
arrow(ax, (6.6, 3.9), (9.5, 4.7), BLUE, lw=2.2)
ax.text(8.0, 4.95, "candidate channel", color=BLUE, ha="center", fontsize=8.5, fontweight="bold")
arrow(ax, (6.6, 3.3), (9.5, 1.7), ORANGE, lw=2.2)
ax.text(7.2, 1.0, "receiver-state\nchannel", color=ORANGE, ha="center", fontsize=8.5, fontweight="bold")
arrow(ax, (11.4, 3.9), (11.4, 2.7), GREY, lw=1.2)
ax.text(11.55, 3.3, "reconciliation", fontsize=7.5, color="#555555", va="center")
ax.text(3.0, 0.9, "trigger, topology, selection and replacement\ndecide when, between whom and which individuals", ha="center", fontsize=7.5, style="italic")
fig.savefig(OUT / "fig2_channels.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 3: profile of the coded set ----------------
prof = {
    "Architecture": [("identical sub-populations", 52), ("island / parallel", 27), ("different algorithms", 17),
                     ("same algorithm, different roles", 14), ("cooperative coevolution", 5), ("master--slave", 4)],
    "Payload": [("best solution(s)", 43), ("whole / merged populations", 18), ("global best as guide", 13),
                ("archive", 8), ("random solutions", 4), ("partial solutions", 4), ("model / knowledge", 4), ("not determined", 23)],
    "Trigger": [("fixed interval", 42), ("stagnation / diversity test", 12), ("every iteration", 12),
                ("rule-based adaptive", 7), ("learned", 5), ("probabilistic", 4), ("not determined", 38)],
    "Receiver channel": [("candidate only", 10), ("leader", 9), ("memory", 2), ("archive", 2), ("shared state", 2),
                         ("not reported by authors", 5), ("not determined", 89)],
}
fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.6))
for ax, (title, items) in zip(axs.ravel(), prof.items()):
    labels = [a.replace("--", "â€“") for a, _ in items][::-1]; vals = [b for _, b in items][::-1]
    cols = [GREY if "not" in l else BLUE for l in labels]
    ax.barh(labels, vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.01, i, str(v), va="center", fontsize=7.5)
    ax.set_title(title, fontsize=9.5, fontweight="bold"); ax.tick_params(labelsize=7.5); ax.set_xlim(0, max(vals) * 1.18)
fig.supxlabel("number of studies (of 114; a study may carry several labels)", fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / "fig3_profile.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 4: evidence audit ----------------
feat = [("Exchange switched off in same model", 2, 0), ("Component ablation (not exchange alone)", 2, 19),
        ("Candidate and state separated", 0, 0), ("Equal function evaluations stated", 4, 5),
        ("Non-parametric test named", 9, 36), ("Multiple-comparison correction named", 3, 2),
        ("Number of runs given", 8, 26), ("Code shared", 3, 5)]
fig, ax = plt.subplots(figsize=(6.6, 3.8))
y = np.arange(len(feat))[::-1]
a = [100 * f[1] / 9 for f in feat]; b = [100 * f[2] / 105 for f in feat]
ax.barh(y + 0.19, a, 0.36, color=BLUE, label="Studies read in full (n = 9)")
ax.barh(y - 0.19, b, 0.36, color=ORANGE, label="Studies coded from passages (n = 105; lower bound)")
for yi, f in zip(y, feat):
    ax.text(100 * f[1] / 9 + 1, yi + 0.19, str(f[1]), va="center", fontsize=7.5)
    ax.text(100 * f[2] / 105 + 1, yi - 0.19, str(f[2]), va="center", fontsize=7.5)
ax.set_yticks(y); ax.set_yticklabels([f[0] for f in feat], fontsize=8)
ax.set_xlabel("share of studies (%)"); ax.set_xlim(0, 110); ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.35, -0.18))
fig.tight_layout(); fig.savefig(OUT / "fig4_audit.pdf", bbox_inches="tight"); plt.close(fig)


# ---------------- Fig 5: per-problem effect of the three arms (bidirectional, K=10) ----------------
def rd(folder, name):
    return list(csv.DictReader(open(R / folder / name)))


cec = rd("analysis_primary_cec", "per_problem_contrasts.csv")
fir = rd("analysis_primary_fir", "per_problem_contrasts.csv")
probs = [f"F{i}" for i in range(1, 13)] + [f"FIR{i}" for i in range(1, 9)]
arms = ("cand", "state", "full"); lab = ("Candidate only", "State only", "Full")
M = np.zeros((3, len(probs))); S = np.zeros_like(M, dtype=bool)
for j, p in enumerate(probs):
    rows = cec if p.startswith("F") and not p.startswith("FIR") else fir
    for i, a in enumerate(arms):
        r = next(x for x in rows if x["direction"] == "both" and x["problem"] == p and x["arm"] == a and x["K"] == "K10")
        M[i, j] = float(r["median_diff_log10"]); S[i, j] = r["outcome"] != "none"
fig, ax = plt.subplots(figsize=(4.2, 6.2))
Mc = np.clip(M, -0.6, 0.6).T
im = ax.imshow(Mc, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
for j in range(len(probs)):
    for i in range(3):
        ax.text(i, j, f"{M[i, j]:+.2f}" + ("*" if S[i, j] else ""), ha="center", va="center", fontsize=7.5,
                color="white" if abs(Mc[j, i]) > 0.4 else "black")
ax.set_yticks(range(len(probs))); ax.set_yticklabels(probs, fontsize=8)
ax.set_xticks(range(3)); ax.set_xticklabels(["Candidate only", "State only", "Full"], fontsize=8.5)
ax.xaxis.tick_top()
ax.axhline(11.5, color="black", lw=1.5)
cb = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.06, orientation="horizontal", location="bottom")
cb.set_label("median change in log10 error (blue = better than no exchange)", fontsize=7.5)
cb.ax.tick_params(labelsize=7)
fig.savefig(OUT / "fig5_effects.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 6: benefits and harms against the exchange interval ----------------
s2 = rd("analysis_kaggle", "per_problem_contrasts.csv")


def cnt(rows, K, arm):
    rs = [r for r in rows if r["direction"] == "both" and r["arm"] == arm and r["K"] == K]
    return sum(r["outcome"] == "benefit" for r in rs), sum(r["outcome"] == "harm" for r in rs)


fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
for ax, (bench, r10, r2, n) in zip(axs, (("CEC2022", cec, [r for r in s2 if r["bench"] == "CEC2022"], 12),
                                          ("FIR", fir, [r for r in s2 if r["bench"] == "FIR"], 8))):
    xs = ["K2", "K10", "K50"]
    for a, c, mk in (("cand", BLUE, "o"), ("state", GREEN, "s"), ("full", RED, "^")):
        ben = [cnt(r10 if K == "K10" else r2, K, a)[0] for K in xs]
        har = [cnt(r10 if K == "K10" else r2, K, a)[1] for K in xs]
        ax.plot(range(3), ben, color=c, marker=mk, ls="-", label=lab[arms.index(a)] + " (better)")
        ax.plot(range(3), har, color=c, marker=mk, ls="--", mfc="white", label=lab[arms.index(a)] + " (worse)")
    ax.set_xticks(range(3)); ax.set_xticklabels(["2", "10", "50"]); ax.set_xlabel("exchange interval $K$")
    ax.set_title(f"{bench} ({n} problems)", fontsize=9.5, fontweight="bold")
axs[0].set_ylabel("problems with a significant\neffect (Holm)")
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, ncol=3, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.22))
fig.tight_layout(); fig.savefig(OUT / "fig6_interval.pdf", bbox_inches="tight"); plt.close(fig)
print("figures written to", OUT)


# ---------------- Fig 7: taxonomy tree ----------------
fig, ax = plt.subplots(figsize=(7.0, 4.6))
ax.set_xlim(0, 15); ax.set_ylim(-0.6, 12); ax.axis("off")
axes_ = [
    ("Architecture", "identical sub-populations, different roles,\ndifferent algorithms, island model,\ncooperative coevolution, rotation, master-slave", "#e8f0fa"),
    ("Payload", "best / random / diverse solutions, populations,\nglobal best as guide, partial solutions,\nmodels, parameters, archives", "#e8f0fa"),
    ("Receiver channel (new)", "candidate only, leader or target, memory,\narchive, step size or covariance,\nvelocity, control parameters, shared state", "#fdf3e6"),
    ("Reconciliation (new)", "none, recompute, clip or renormalise,\nexplicit reset, implicit reset", "#fdf3e6"),
    ("Trigger", "fixed interval, every iteration, stagnation,\nprobabilistic, rule-based, learned", "#e8f0fa"),
    ("Topology and policies", "ring, star, full, random, grid, hierarchical,\nshared pool; selection and replacement", "#e8f0fa"),
    ("Purpose", "diversity, intensification,\nresource reallocation, repair", "#e8f0fa"),
]
box(ax, 0.1, 5.0, 2.6, 2.0, "Information\nexchange\nbetween\ncomponents", "#f3f3f3", bold=True)
ys = np.linspace(10.9, 0.3, len(axes_))
for (name, codes, col), y in zip(axes_, ys):
    box(ax, 3.4, y - 0.55, 3.8, 1.1, name, col, fs=7.2, bold=True)
    ax.text(7.5, y, codes, va="center", fontsize=7.3)
    arrow(ax, (2.7, 6.0), (3.4, y), GREY, lw=0.9, style="-")
fig.savefig(OUT / "fig7_taxonomy.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 8: evidence by application domain ----------------
dom = [("Production, cloud and\nservice scheduling", 16, 1, 2, 13), ("Feature selection\nand data mining", 13, 0, 7, 6),
       ("Routing, path planning\nand trajectories", 11, 0, 1, 10), ("Power, energy and\nstructural systems", 10, 1, 0, 9),
       ("Engineering design,\nestimation and control", 10, 0, 1, 9), ("Biology and medicine", 4, 0, 0, 4), ("Finance", 2, 0, 1, 1)]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
yy = np.arange(len(dom))[::-1]
off = np.array([d[2] for d in dom]); comp = np.array([d[3] for d in dom]); none = np.array([d[4] for d in dom])
ax.barh(yy, off, color=GREEN, label="exchange switched off")
ax.barh(yy, comp, left=off, color=ORANGE, label="component ablation only")
ax.barh(yy, none, left=off + comp, color=GREY, label="none seen")
for y_, d in zip(yy, dom):
    ax.text(d[1] + 0.3, y_, str(d[1]), va="center", fontsize=8)
ax.set_yticks(yy); ax.set_yticklabels([d[0] for d in dom], fontsize=8)
ax.set_xlabel("number of studies (total at the end of each bar)"); ax.legend(fontsize=7.5, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "fig8_domains.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 9: design of the controlled study ----------------
fig, ax = plt.subplots(figsize=(7.0, 3.9))
ax.set_xlim(0, 14); ax.set_ylim(-1.2, 8); ax.axis("off")
box(ax, 0.2, 5.0, 3.6, 2.2, "HBA component\n$N=30$, leader: prey", "#e8f0fa", bold=True)
box(ax, 0.2, 0.8, 3.6, 2.2, "MPA component\n$N=30$, leader: elite,\nmemory, FADs", "#e8f0fa", bold=True)
arrow(ax, (3.8, 6.1), (5.2, 4.8), BLUE, lw=1.6); arrow(ax, (3.8, 1.9), (5.2, 3.2), BLUE, lw=1.6)
box(ax, 5.2, 3.2, 3.0, 1.6, "every $K$ iterations:\nbest-ever solution\nsent to the other", "#f3f3f3", fs=8)
ax.text(6.7, 2.7, "directions: HBA to MPA,\nMPA to HBA, or both", ha="center", va="top", fontsize=7.3, style="italic")
arrows = [("none", "no exchange", "#f3f3f3"), ("candidate only", "migrant replaces worst;\ncannot become leader", "#e8f0fa"),
          ("state only", "migrant not inserted;\nreplaces leader if better", "#fdf3e6"), ("full", "migrant inserted and\nbecomes leader if better", "#e6f3ea")]
for k, (nm, ds, col) in enumerate(arrows):
    y = 6.6 - k * 1.85
    box(ax, 9.4, y - 0.7, 4.4, 1.5, nm + "\n" + ds, col, fs=7.6)
    arrow(ax, (8.2, 4.0), (9.4, y + 0.05), GREY, lw=0.9)
ax.text(11.6, 7.75, "four arms (2 x 2 design)", ha="center", fontsize=8.5, fontweight="bold")
ax.text(1.0, -0.9, "30 paired runs per cell; CEC2022 F1-F12 and 8 FIR problems; 10,200 runs in total", fontsize=7.5)
fig.savefig(OUT / "fig9_design.pdf", bbox_inches="tight"); plt.close(fig)
print("extra figures written")
