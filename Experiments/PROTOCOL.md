# Protocol: separating the candidate channel from the receiver-state channel

Written 13 Nov 2026, **before any experimental run**. Any later change goes in the DEVIATIONS section at the bottom, with the reason.

## Question
In a two-component hybrid, does the benefit of exchange come from the *candidate* that is sent, from the change it causes in the *receiver's state*, or from both together (and do they interact)?

## System under test
- Backbone: the MPHB port in `La-Kaie/lakaie/algorithms` (HBA population A and MPA population B, N = 30 each, MPA marine memory and FADs perturbation as in the authors' code). **No learned mediator.** MPHB has no exchange between the components (each uses its own leader), so it is the no-exchange arm.
- Fixed generic exchange protocol: every K iterations each *sending* component transmits its best-ever solution (leader) with its fitness. The receiver replaces its worst individual (WORST replacement). No function evaluations are spent on exchange, so all arms use exactly 2N + 3N·T evaluations.
- Directions: `HtoM` (receiver MPA), `MtoH` (receiver HBA), `both` (simultaneous).

## Receiver state studied
The **leader**: HBA's prey position, MPA's elite (top predator). Both steer every move of the receiver. The MPA marine memory (previous population and fitness) is kept consistent when a candidate is inserted (the migrant is also written to the memory slot; otherwise memory saving would immediately undo it). **The memory is therefore not a separate factor in this study; this is a stated limitation.**

## Arms (2 x 2 factorial on the two channels)
| Arm | Candidate channel (migrant inserted into receiver population) | State channel (receiver leader replaced by donor best, if better) |
|---|---|---|
| `none` | no | no |
| `cand` | yes | **no**: migrant is flagged *foreign* and cannot become the leader until the individual is replaced by one of the receiver's own candidates |
| `state` | no | yes |
| `full` | yes | yes (migrant is a population member and the leader) |

## Settings
- Benchmarks: CEC2022 F1--F12, D = 20, MaxFE = 200 000 (T = 2221); FIR cases 1--8, D = 31, MaxFE = 150 000 (T = 1666), as in the MPHBS protocol and the existing `lakaie` wrappers.
- 30 independent runs per cell. Seed = (20261113, problem id, run index); all arms share the seed, so the initial populations are identical across arms (common random numbers).
- **Primary design:** K = 10, all three directions, all four arms (1 + 3 x 3 = 10 configurations).
- **Secondary (sensitivity):** K = 2 and K = 50, direction `both`, arms `cand`, `state`, `full` (6 further configurations).
- Output per run: final best (CEC: error F - F*; FIR: raw fitness), the best-so-far curve at 100 checkpoints, number of exchanges, and for each receiver the number of exchanges in which the migrant was better than the receiver's current leader (how often the state channel could act).

## Pre-registered checks (must pass before the campaign)
1. The `none` arm is bit-identical to `mphb.run` for the same seed (several seeds, CEC and FIR).
2. Every arm uses exactly 2N + 3N·T evaluations.
3. Unit checks: in `cand` the leader is unchanged and the migrant is in the population; in `state` the population is unchanged and the leader is replaced; in `full` both.

## Analysis (all two-sided, exploratory, no directional hypothesis fixed in advance)
- Per problem and contrast, Wilcoxon signed-rank test on the 30 paired final values (log10(value + 1e-8) for CEC, raw for FIR ranks are identical), Holm correction across the problems of a benchmark. Contrasts versus `none`: `cand`, `state`, `full`.
- Effect size: paired median difference of log10 values with a bootstrap 95% interval.
- **Interaction**: for each run, I = (full - none) - (cand - none) - (state - none) on the log scale; reported as the paired median with bootstrap interval.
- **Harm rate**: share of problems where an arm is significantly worse than `none` (Holm-adjusted p < 0.05), and the share of runs where it is worse.
- **Channel activity**: share of exchanges in which the migrant beat the receiver's leader.
- Friedman test across problems within each benchmark per direction, as a summary only.
- Result categories reported as they come: benefit, no difference, harm. A null or mixed finding is reported as such.

## Not done in this study (limitations to state)
- Receivers are HBA and MPA only in the main study. A SHADE receiver was added afterwards (Addendum A1); CMA-ES and channels that write into the success-history memory are not included.
- One exchange protocol (best-to-worst). Other payloads and policies are not tested.
- A learned mediator (MPHBS) is deliberately excluded.

## DEVIATIONS
- **D1 (13 Nov 2026, before the campaign):** the FIR objective is evaluated with `fastfir.py` (stopband as the exact quadratic form, passband with a precomputed DFT matrix) instead of lakaie's 2048-point FFT, because the FFT version made the campaign impractically slow on this machine (10-core laptop, 1.3 GHz, parallel speed-up about 1.4x). Values agree with the FFT objective to a relative difference of 5.5e-15 (`test_fastfir.py`). Pre-registered check 1 was run with lakaie's own objective on both sides and is unaffected.
- **D2 (13 Nov 2026, before the campaign):** a timing pilot exposed two runner bugs (an invalid direction label for the `none` arm; worker processes ignoring `--out`). Both were fixed and the contaminated pilot files were deleted before any campaign run. No result from the pilot was used.
- **D3 (13 Nov 2026):** because of the compute limits above, the campaign is run in two stages. Stage 1 is the primary design (K = 10, 10 configurations, 20 problems). Stage 2 is the secondary sensitivity design (K = 2 and 50), run only if Stage 1 finishes and time allows. The analysis plan is unchanged.
- **D4 (13 Nov 2026, during Stage 1):** while collecting the Kaggle results (Stage 2), the zip was extracted into the laptop's `results/` folder by mistake. Because the zip stores paths as `raw/...`, this overwrote the laptop's no-exchange (`none`) files and added Kaggle's K = 2/50 files to `results/raw`. Detected within minutes and repaired before any analysis: Kaggle's results were moved to `results/raw_kaggle/` (4200 files, verified identical to the zip), and the Kaggle-origin folders (all `none` and all `_K2`/`_K50`) were deleted from `results/raw`. The laptop's own `none` runs for problems finished before the repair are regenerated after Stage 1 ends by re-running `run_campaign.py` (it skips existing files; runs are deterministic given the seed). No laptop non-`none` file was touched. **Rule kept:** each stage is analysed against the no-exchange runs from its own machine; Kaggle `none` is never used for Stage 1.
- **D5 (13 Nov 2026, during Stage 1):** the laptop needs about 4 more hours for the FIR problems, whereas Kaggle runs them roughly five times faster. Stage 1 is therefore split **by benchmark**: CEC2022 F1-F12 on the laptop, FIR 1-8 on Kaggle. Each benchmark is analysed with a no-exchange baseline from the *same machine*, and the Holm correction is applied within a benchmark, so no contrast mixes machines. Design, seeds, settings and analysis are unchanged. Laptop FIR runs are not used (any FIR files already on the laptop are deleted). Stage 2 (K = 2, 50) was run entirely on Kaggle (CEC2022 and FIR).
- **D6 (13 Nov 2026, analysis stage; post hoc):** the pre-registered tables count significant benefits and harms, but many significant CEC2022 differences are smaller than 0.001 log10 units. After seeing the results a *practical-size threshold* of |median paired difference| >= 0.05 log10 (about 12% in error) was added as a second count (`make_tables.py`). It is labelled post hoc in the manuscript and does not replace the pre-registered counts, which are reported alongside it.


## ADDENDUM A2 (diversity-logging follow-up; run after the main study and before A1)
Added after seeing the main results; exploratory, not pre-registered. Code: `chan_div.py`, `run_div.py`, `analyze_div.py`. Results: `results/div/`, `results/analysis_div/summary.csv`.
- **Question:** is the harm from exchange accompanied by loss of diversity or by duplicate individuals in the receiver?
- **Design:** bidirectional exchange, K = 10, arms none, cand, state, full; 11 problems chosen after the main results (CEC2022 F1, F3-F7, F12, those with the clearest effects; FIR1, FIR3, FIR5, FIR8); 30 paired runs with the main-study budgets and seeds (`[20261113, problem id, run]`); 1,320 runs, run on the laptop.
- **Logging:** the loop of `chan.run`, with diversity and duplicate counts of both populations recorded after every iteration (stored every 10th). Logging draws no random numbers. CEC2022 final values matched the main campaign exactly; FIR values (main runs from Kaggle) agreed to about 1e-12.
- **Measures:** diversity = root-mean-square distance to the centroid, each dimension scaled by its range, divided by sqrt(D). Duplicates = N minus the number of distinct individuals after rounding to 1e-10 of the range. Each run is summarised by the mean over the second half of the stored log.
- **Analysis:** Wilcoxon signed-rank against `none` per problem, Holm-corrected across the three arms within a problem; Spearman correlation across problem-arm cells between the change in diversity or duplicates and the change in log10 error (the cells are not independent).
- **Result (summary):** diversity loss accompanied gains as well as harm and did not explain it (rho = 0.21, p = 0.24); candidate insertion produced many duplicates on some CEC2022 problems, but their number did not predict the harm.

## ADDENDUM A1 (2 Dec 2026, after the main study and the diversity follow-up): third receiver, SHADE + HBA
Added after seeing the main results; exploratory, not pre-registered. Code: `chan_shade.py`, `run_shade.py`, `test_shade.py`, `analyze_shade.py`. Results: `results/shade/`, `results/analysis_shade/`, `Manuscript/sections/tab_shade.tex`, `Manuscript/figures/fig11_shade.pdf`.
- **System:** HBA (as in `chan.py`) paired with SHADE (success-history memory H = 10, external archive, current-to-pbest/1, p in [2/N, 0.2]). N = 30 per component; every K = 10 iterations each sender transmits its best solution and the receiver replaces its worst individual; no evaluation is spent on exchange (2N + 2N*T evaluations in every arm).
- **Design:** directions HtoS (SHADE receives), StoH (HBA receives), both; arms none, cand, state, full; K = 10 only; the same 20 problems (CEC2022 F1-F12, D = 20, 200,000 evaluations; FIR1-8, 150,000); 30 paired runs; seeds `[20261201, problem id, run]`; 6,000 runs, all status ok, run on the laptop in 104 minutes.
- **Channel definitions for SHADE:** cand = migrant inserted and flagged foreign (until a trial of its own replaces it, its successes do not update memory or archive); state = copy of the migrant added to the external archive only (population unchanged); full = migrant inserted, not flagged, and copy added to the archive. For the HBA receiver: cand = migrant inserted (flagged foreign for leader updates), state = leader replaced if better, full = both. The SHADE state arm is archive injection, not a write into the success-history memory, so it is not equivalent to the leader channel.
- **Checks before the campaign (`test_shade.py`):** identical budget and determinism in all arms and directions; `none` independent of direction; arm behaviour on a hand-made state (population, archive, foreign flag); a fully foreign population leaves memory and archive untouched.
- **Analysis:** as in the main study (Wilcoxon signed-rank on 30 paired values, Holm within benchmark, direction and arm; practical threshold 0.05 log10, post hoc as D6; interaction I = full - cand - state + none). The reported value is the best of the two components, as in the main study, so a change in a weaker receiver may not reach it.
- **Result (summary):** mostly no significant difference; practical harms only on SHADE as receiver in arms that insert a candidate (F4, F7); one gain of several orders of magnitude on F3 (SHADE receiving) and a 0.83 gain on F3 (HBA receiving, leader replaced); interaction significant on 4 of 12 CEC2022 problems with HBA receiving.
