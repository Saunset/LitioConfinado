"""Correlacion de valencia 2s^2 <-> 2p^2: MCHF de dos configuraciones con orbitales comunes.

|Psi> = c1 |1s2 2s2 2p^q  LS> + c2 |1s2 2p^(q+2) LS>.  La energia es
    E = c1^2 E1 + c2^2 E2 + 2 c1 c2 kappa G^1(2s,2p),
que con c1, c2 fijos es otra expresion lineal en I, F^k, G^k, asi que se usa el mismo SCF.
kappa = (1/3) sqrt[(S-M)(S+M+1)] con S=(3-v)/2, M=(q-3)/2 (casi-espin, v = senioridad).

Uso: python correlacion_valencia.py cruces SALIDA.csv [procesos]
"""
import csv
import itertools
import math
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from barrido_terminos import cruces_de
from hf_general import ATOMS, FEDVR, energy, scf, term_expression

SENIORIDAD = {"1S": 0, "2P": 1, "3P": 2, "1D": 2}


def kappa(q, term):
    S, M = (3 - SENIORIDAD[term]) / 2, (q - 3) / 2
    return math.sqrt((S - M) * (S + M + 1)) / 3


def _remap(E, mp):
    return {(k[0], mp[k[1]]) if k[0] == "I" else (k[0], k[1], *sorted((mp[k[2]], mp[k[3]]))): v for k, v in E.items()}


def expresiones(q, term):
    """E1 y E2 sobre los mismos orbitales (0=1s, 1=2s, 2=2p)."""
    s1 = [(1, 0, 2), (2, 0, 2)] + ([(2, 1, q)] if q else [])
    s2 = [(1, 0, 2), (2, 1, q + 2)]
    return term_expression(s1, term), _remap(term_expression(s2, term), {0: 0, 1: 2})


def mchf(grid, q, term, c0=(0.95, 0.3), tol=1e-9):
    """Estado mas bajo de la simetria. Devuelve dict(E, c1, c2, C, conv)."""
    E1, E2 = expresiones(q, term); kap = kappa(q, term)
    sh = [(1, 0, 2), (2, 0, 2), (2, 1, 2)]
    c1, c2 = c0; c2 = -abs(c2); C, Eold = None, np.inf
    for it in range(200):
        E = {}
        for ex, w in ((E1, c1 * c1), (E2, c2 * c2), ({("G", 1, 1, 2): 1.0}, 2 * c1 * c2 * kap)):
            for k, v in ex.items():
                E[k] = E.get(k, 0.0) + w * v
        r = scf(grid, sh, E, guess=C, maxit=60 if C else 300)
        C = r["C"]
        a, b = energy(grid, sh, E1, C), energy(grid, sh, E2, C)
        v = kap * energy(grid, sh, {("G", 1, 1, 2): 1.0}, C)
        w, U = np.linalg.eigh([[a, v], [v, b]])
        c1, c2 = U[:, 0] * (1 if U[0, 0] >= 0 else -1)
        if abs(w[0] - Eold) < tol and r["conv"]:
            return dict(E=w[0], c1=c1, c2=c2, C=C, conv=True)
        Eold = w[0]
    return dict(E=w[0], c1=c1, c2=c2, C=C, conv=False)


def hf(grid, occ, term):
    sh = [(1, 0, 2)] + ([(2, 0, occ[0])] if occ[0] else []) + ([(2, 1, occ[1])] if occ[1] else [])
    return scf(grid, sh, term_expression(sh, term))["E"]


# simetrias en competencia: ("mc", q, LS) o ("hf", (2s, 2p), LS)
ESTADOS = {
    "Be": [("mc", 0, "1S"), ("hf", (1, 1), "3P"), ("hf", (0, 2), "3P")],
    "B": [("mc", 1, "2P"), ("hf", (1, 2), "4P"), ("hf", (0, 3), "4S")],
    "C": [("mc", 2, "3P"), ("hf", (1, 3), "5S")],
    "N": [("hf", (2, 3), "4S"), ("hf", (1, 4), "4P"), ("mc", 3, "2P")],
    "O": [("hf", (2, 4), "3P"), ("hf", (1, 5), "3P"), ("mc", 4, "1S")],
}


def ener(s, e, R, V0):
    """V0=None: pared impenetrable."""
    g = FEDVR(ATOMS[s], rmax=R, n=14) if V0 is None else FEDVR(ATOMS[s], R, V0, n=14)
    if e[0] == "hf":
        return hf(g, e[1], e[2])
    r = mchf(g, e[1], e[2])
    if not r["conv"]:
        print("no converge", s, e, R, V0, r["E"], flush=True)
    return r["E"]


def cruces(a):
    s, V0, R = a
    f = lambda e: f"{'mc' if e[0] == 'mc' else '2s%d2p%d' % e[1]} {e[2]}"
    return [dict(atomo=s, V0="inf" if V0 is None else V0, R_cruce=x, estado_menor_R=f(A), estado_mayor_R=f(B))
            for x, A, B in cruces_de(lambda e, x: ener(s, e, x, V0), ESTADOS[s], R, xtol=1e-5)]


if __name__ == "__main__":
    from multiprocessing import Pool
    # se reparte cada barrido en tramos que comparten el extremo
    jobs = []
    for s, V0 in itertools.product(ESTADOS, (1.0, 5.0, None)):
        R = np.arange(0.6, 4.01, 0.2) if V0 is None else np.concatenate([np.arange(0.1, 1, 0.1), np.arange(1, 4.01, 0.2)])
        jobs += [(s, V0, R[i:i + 8]) for i in range(0, len(R) - 1, 6)]
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as p:
        rows = {(r["atomo"], r["V0"], round(r["R_cruce"], 3)): r for x in p.imap(cruces, jobs, chunksize=1) for r in x}
    rows = list(rows.values())                                # sin los repetidos del solape
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)
