from pathlib import Path
import sys, time
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from lakaie.benchmarks.fir import FIRProblem
from fastfir import FastFIRProblem

rng = np.random.default_rng(0)
worst = 0.0
for cid in range(1, 9):
    a, b = FIRProblem(cid), FastFIRProblem(cid)
    X = np.vstack([rng.uniform(-1, 1, (2000, a.dim)),
                   rng.normal(0, 0.05, (2000, a.dim)),          # small-fitness region
                   np.zeros((1, a.dim))])
    fa, fb = a(X), b(X)
    rel = np.max(np.abs(fa - fb) / np.maximum(np.abs(fa), 1e-300))
    worst = max(worst, rel)
    Xb = rng.uniform(-1, 1, (30, a.dim))
    t0 = time.time(); [a(Xb) for _ in range(300)]; ta = time.time() - t0
    t0 = time.time(); [b(Xb) for _ in range(300)]; tb = time.time() - t0
    print(f"FIR{cid}: max rel diff {rel:.2e}   fft {ta/300*1e3:.2f} ms/batch  fast {tb/300*1e3:.2f} ms/batch  ({ta/tb:.1f}x)")
assert worst < 1e-9, worst
print("fast FIR objective agrees with the FFT version; worst relative difference", f"{worst:.2e}")
