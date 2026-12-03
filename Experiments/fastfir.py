"""Faster, mathematically equivalent FIR objective (DEVIATION D1 in PROTOCOL.md).

lakaie's FIRProblem evaluates F(h) = Wp*MSEp + Ws*MSEs with a 2048-point FFT and fancy indexing.
Here the stopband term uses the exact quadratic form h^T Q h and the passband term uses a
precomputed real/imag DFT matrix restricted to the passband bins. Values agree with the FFT
version to rounding error (checked in test_fastfir.py)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from lakaie.benchmarks.fir import FIRProblem


class FastFIRProblem(FIRProblem):
    def __init__(self, case_id, spec=None):
        super().__init__(case_id, spec)
        n = np.arange(self.dim)
        om = np.pi * self.w[self.P]
        self._Cp = np.ascontiguousarray(np.cos(np.outer(n, om)))          # (dim, nP)
        self._Sp = np.ascontiguousarray(-np.sin(np.outer(n, om)))
        self._Q = self.stopband_quadratic_form() if self.S.size else None
        self._nP, self._nS = self.P.size, self.S.size

    def __call__(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        mse_p = 0.0
        if self._nP:
            re, im = X @ self._Cp, X @ self._Sp
            mse_p = np.mean((np.sqrt(re * re + im * im) - 1.0) ** 2, axis=1)
        mse_s = np.einsum("ij,jk,ik->i", X, self._Q, X) if self._nS else 0.0
        return self.Wp * mse_p + self.Ws * mse_s
