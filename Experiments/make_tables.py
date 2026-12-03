"""Generate the LaTeX tables of Section 8 directly from the analysis CSVs (no hand-copied numbers)."""
import csv
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
OUT = Path(__file__).resolve().parent.parent / "Manuscript" / "sections"
THRESH = 0.05      # post-hoc practical-size threshold, log10 units (about 12% in error)
DIRS = (("HtoM", r"HBA$\to$MPA"), ("MtoH", r"MPA$\to$HBA"), ("both", "both"))
ARMS = ("cand", "state", "full")


def rd(folder, name):
    return list(csv.DictReader(open(R / folder / name)))


cec = rd("analysis_primary_cec", "per_problem_contrasts.csv")
fir = rd("analysis_primary_fir", "per_problem_contrasts.csv")
ceci = rd("analysis_primary_cec", "per_problem_interaction.csv")
miri = rd("analysis_primary_fir", "per_problem_interaction.csv")


def counts(rows, d, arm, K="K10"):
    rs = [r for r in rows if r["direction"] == d and r["arm"] == arm and r["K"] == K]
    ben = sum(r["outcome"] == "benefit" for r in rs)
    har = sum(r["outcome"] == "harm" for r in rs)
    pb = sum(r["outcome"] == "benefit" and abs(float(r["median_diff_log10"])) >= THRESH for r in rs)
    ph = sum(r["outcome"] == "harm" and abs(float(r["median_diff_log10"])) >= THRESH for r in rs)
    return ben, len(rs) - ben - har, har, pb, ph, len(rs)


# ---- Table 1: outcome counts, primary design
lines = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Outcome of each channel arm against no exchange, primary design ($K=10$). Cells give the number of problems with a significant benefit / no significant difference / a significant harm (Wilcoxon signed-rank test on 30 paired runs, Holm-corrected within benchmark, direction and arm). The bracket gives how many of the significant benefits and harms also have an effect of at least $0.05$ in $\log_{10}$ error (about 12\%); this threshold was chosen after seeing the results.}\label{tab:counts}",
         r"\begin{tabular}{llccc}", r"\toprule",
         r"Benchmark & Direction & Candidate only & State only & Full\\", r"\midrule"]
for bench, rows in (("CEC2022 (12)", cec), ("FIR (8)", fir)):
    for d, lab in DIRS:
        cells = []
        for a in ARMS:
            b, n, h, pb, ph, _ = counts(rows, d, a)
            cells.append(f"{b} / {n} / {h} [{pb}\\,/\\,{ph}]")
        lines.append(f"{bench} & {lab} & " + " & ".join(cells) + r"\\")
        bench = ""
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_counts.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---- Table 2: per-problem effects, direction 'both', with interaction
def effect_row(rows, inter, p):
    cells = []
    for a in ARMS:
        r = next(x for x in rows if x["direction"] == "both" and x["problem"] == p and x["arm"] == a and x["K"] == "K10")
        cells.append(f"{float(r['median_diff_log10']):+.3f}" + ("$^{*}$" if r["outcome"] != "none" else ""))
    i = next(x for x in inter if x["direction"] == "both" and x["problem"] == p and x["K"] == "K10")
    cells.append(f"{float(i['interaction_median']):+.3f}" + ("$^{*}$" if float(i["p_holm"]) < 0.05 else ""))
    none = next(x for x in rows if x["direction"] == "both" and x["problem"] == p and x["arm"] == "cand" and x["K"] == "K10")["median_none"]
    return f"{p} & {float(none):.3g} & " + " & ".join(cells) + r"\\"


lines = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Bidirectional exchange ($K=10$): median paired difference in $\log_{10}$ error against no exchange (negative is better), per problem, with the interaction term $I=(\text{full}-\text{none})-(\text{cand}-\text{none})-(\text{state}-\text{none})$ (negative means the two channels together do better than the sum of their separate effects). $^{*}$ Holm-adjusted $p<0.05$. For CEC2022 the error is $F-F^{*}$ and the floor is $10^{-8}$; for FIR it is the raw fitness.}\label{tab:both}",
         r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Problem & Median error, none & Candidate & State & Full & Interaction\\", r"\midrule"]
for p in [f"F{i}" for i in range(1, 13)]:
    lines.append(effect_row(cec, ceci, p))
lines.append(r"\midrule")
for p in [f"FIR{i}" for i in range(1, 9)]:
    lines.append(effect_row(fir, miri, p))
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_both.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---- Table 3: sensitivity to exchange interval (Stage 2, Kaggle only; direction both)
s2 = rd("analysis_kaggle", "per_problem_contrasts.csv")
lines = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Sensitivity to the exchange interval $K$ (bidirectional exchange; benefit / no difference / harm, with the practical-size count in brackets, as in Table~\ref{tab:counts}). All runs of $K=2$ and $K=50$, and their own no-exchange baseline, were run on one machine (Kaggle); $K=10$ comes from the primary design (CEC2022 on the laptop, FIR on Kaggle).}\label{tab:sens}",
         r"\begin{tabular}{llccc}", r"\toprule", r"Benchmark & $K$ & Candidate only & State only & Full\\", r"\midrule"]
for bench, rows10, rows2 in (("CEC2022 (12)", cec, [r for r in s2 if r["bench"] == "CEC2022"]),
                             ("FIR (8)", fir, [r for r in s2 if r["bench"] == "FIR"])):
    first = True
    for K in ("K2", "K10", "K50"):
        rows = rows10 if K == "K10" else rows2
        cells = []
        for a in ARMS:
            b, n, h, pb, ph, _ = counts(rows, "both", a, K)
            cells.append(f"{b} / {n} / {h} [{pb}\\,/\\,{ph}]")
        lines.append((bench if first else "") + f" & {K[1:]} & " + " & ".join(cells) + r"\\")
        first = False
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_sensitivity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---- numbers quoted in the text
print("practical counts (benefit, none, harm, practical benefit, practical harm):")
for bench, rows in (("CEC", cec), ("FIR", fir)):
    for d, _ in DIRS:
        print(bench, d, {a: counts(rows, d, a)[:5] for a in ARMS})
act = {r["config"]: r for r in rd("analysis_primary_fir", "channel_activity.csv")}
print("FIR activity", {k: (v["share_better_than_HBA_leader"][:5], v["share_better_than_MPA_leader"][:5]) for k, v in act.items() if "state" in k})
act = {r["config"]: r for r in rd("analysis_primary_cec", "channel_activity.csv")}
print("CEC activity", {k: (v["share_better_than_HBA_leader"][:5], v["share_better_than_MPA_leader"][:5]) for k, v in act.items() if "state" in k})
