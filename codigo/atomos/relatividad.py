"""Correccion relativista de primer orden (masa-velocidad + Darwin nuclear) en los cambios de estado base.

    dE = -(alpha^2/8) <p^4> + (pi alpha^2 Z/2) rho_s(0),   con los orbitales de Hartree-Fock.
Uso: python relatividad.py SALIDA.csv
"""
import csv
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

from hf_general import ATOMS, FEDVR, energy_expression, parse_config, scf

A2 = (1 / 137.035999) ** 2
# (atomo, estado de adentro, estado de afuera, V0, radio del cambio)
CASOS = [("Li", "1s2 2p1 2P", "1s2 2s1 2S", 5.0, 2.804), ("Be", "1s2 2p2 3P", "1s2 2s2 1S", 5.0, 1.855),
         ("B", "1s2 2s1 2p2 4P", "1s2 2s2 2p1 2P", 5.0, 1.717), ("C", "1s2 2s1 2p3 5S", "1s2 2s2 2p2 3P", 5.0, 1.546),
         ("N", "1s2 2s1 2p4 4P", "1s2 2s2 2p3 4S", 5.0, 0.861), ("O", "1s2 2p6 1S", "1s2 2s2 2p4 3P", None, 1.117),
         ("F", "1s2 2s1 2p6 2S", "1s2 2s2 2p5 2P", None, 0.969)]


def energia(s, estado, R, V0):
    """(E de Hartree-Fock, correccion relativista)."""
    cfg, t = estado.rsplit(" ", 1)
    Z = ATOMS[s]
    g = FEDVR(Z, rmax=R, n=14) if V0 is None else FEDVR(Z, R, V0, n=14)
    sh = parse_config(cfg)
    r = scf(g, sh, energy_expression(sh, t))
    rel = 0.0
    for (n, l, q), c in zip(sh, r["C"]):
        Tc = (g.T + np.diag(l * (l + 1) / (2 * g.r ** 2))) @ c
        rel -= A2 / 2 * q * (Tc @ Tc)                          # <p^4> = 4 |T psi|^2
        if l == 0:
            R0 = np.polyval(np.polyfit(g.r[:4], c[:4] / g.sw[:4] / g.r[:4], 3), 0)
            rel += A2 * Z / 8 * q * R0 ** 2                    # rho_s(0) = R(0)^2 / 4 pi
    return r["E"], rel


if __name__ == "__main__":
    rows = []
    for s, a, b, V0, R in CASOS:
        def f(x):
            (e1, r1), (e2, r2) = energia(s, a, x, V0), energia(s, b, x, V0)
            return e1 - e2, r1 - r2
        g0, d = f(R)
        rows.append(dict(atomo=s, V0="inf" if V0 is None else V0, adentro=a, afuera=b, R=R, rel_mHa=d * 1e3,
                         dR=-d / ((f(R + 0.01)[0] - g0) / 0.01)))
        print(rows[-1], flush=True)
    for s, cfg, ref in (("Be", "1s2 2s2 1S", -2.87), ("Ne", "1s2 2s2 2p6 1S", -144.8)):
        print(s, "libre", round(energia(s, cfg, None, 0.0)[1] * 1e3, 2), "mHa; Dirac-Fock menos HF:", ref)
    with open(sys.argv[1], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
