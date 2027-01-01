"""Lección 3. De dónde sale el 1/3 del intercambio 1s-2p.

Hace la integral angular sobre las direcciones de los dos electrones para m = -1, 0, 1.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss

x, wx = leggauss(8)                                       # cos(theta)
fi = 2 * np.pi * np.arange(8) / 8
X, F = [a.ravel() for a in np.meshgrid(x, fi, indexing="ij")]
W = np.repeat(wx, 8) * 2 * np.pi / 8                      # pesos de dOmega
S = np.sqrt(1 - X**2)
cos_gamma = np.outer(X, X) + np.outer(S, S) * np.cos(F[:, None] - F[None, :])

Y00 = np.full(X.size, 1 / np.sqrt(4 * np.pi), complex)
Y1 = {0: np.sqrt(3 / (4 * np.pi)) * X + 0j,
      1: -np.sqrt(3 / (8 * np.pi)) * S * np.exp(1j * F),
      -1: np.sqrt(3 / (8 * np.pi)) * S * np.exp(-1j * F)}


def peso(Y, k):
    """Factor de G^k en el intercambio entre Y00 y Y."""
    P = {0: np.ones_like(cos_gamma), 1: cos_gamma, 2: 1.5 * cos_gamma**2 - 0.5}[k]
    return ((W * Y00 * Y.conj()) @ P @ (W * Y00 * Y)).real


if __name__ == "__main__":
    for m, Y in Y1.items():
        w = [peso(Y, k) for k in (0, 1, 2)]
        print(f"1s-2p, m = {m:2d}:  k=0 {w[0]:.6f}   k=1 {w[1]:.6f}   k=2 {w[2]:.6f}")
        assert np.allclose(w, [0, 1 / 3, 0], atol=1e-12)
    print(f"1s-2s:          k=0 {peso(Y00, 0):.6f}")
    assert abs(peso(Y00, 0) - 1) < 1e-12
