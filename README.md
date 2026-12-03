# Candidate and receiver-state channels in hybrid metaheuristics

Code and per-run results for controlled experiments that switch two exchange channels on and off separately:
inserting a candidate into the receiver, and updating the receiver's adaptive state.

Design, analysis plan, deviations and the later SHADE addendum are in [`Experiments/PROTOCOL.md`](Experiments/PROTOCOL.md).
The diversity-logging follow-up (`chan_div.py`, `run_div.py`, `analyze_div.py`) was exploratory and added after the main study.

## Layout
| Path | Content |
|---|---|
| `Experiments/chan*.py` | the exchange arms: HBA + MPA, diversity logging, HBA + SHADE |
| `Experiments/run_*.py` | resumable runners, one JSON file per run |
| `Experiments/analyze*.py`, `make_*.py` | statistics, tables and figures (written to `Manuscript/`, created locally) |
| `Experiments/test_*.py` | checks run before the campaigns |
| `Experiments/results/raw` | main design (K = 10), CEC2022 runs used in the analysis |
| `Experiments/results/raw_kaggle_fir` | main design, filter-design runs |
| `Experiments/results/raw_kaggle` | secondary design (K = 2, 50) |
| `Experiments/results/div`, `shade` | follow-up campaigns |
| `Experiments/results/analysis_*` | summary CSV files |
| `lakaie/` | algorithm and benchmark modules, copied from https://github.com/abinaya-g/la-kaie (commit 0b20ca4f) |

## Setup
```
pip install -r requirements.txt
```
The CEC2022 functions use the official competition code and data, which are not redistributed here.
Copy `third_party/cec2022_official/` from the la-kaie repository at the commit above into the root of this repository.
A C++ compiler is needed to build the library.

## Run
```
cd Experiments
python test_chan.py
python run_campaign.py --workers 6 --runs 30 --limit-configs primary
python analyze.py --raw results/raw --out results/analysis
python run_shade.py --workers 6
python analyze_shade.py
```
Existing result files are skipped by the runners, so delete or move a results folder to recompute it.
