"""Convergencia de la base STO frente al limite de Hartree-Fock (FE-DVR).

Bases (por bloque de simetria l; todas las funciones con n = l + 1):
  global  M      : M funciones even-tempered en todo el espacio (2 parametros por bloque)
  separada Mi+Me : Mi funciones interiores y Me exteriores, unidas por continuidad de P en Rc
                   (4 parametros por bloque)
Los exponentes son zeta_k = zmin (zmax/zmin)^(k/(M-1)); se optimizan ln(zmin) y ln(zmax).

Uso: python estudio_bases.py SALIDA.csv [procesos]
"""
import csv
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_general import ATOMS, BasisOps, FEDVR, STOFunction, eav_expression, parse_config, scf

GROUND = {"He": "1s2", "Li": "1s2 2s1", "Be": "1s2 2s2", "B": "1s2 2s2 2p1", "C": "1s2 2s2 2p2",
          "N": "1s2 2s2 2p3", "O": "1s2 2s2 2p4", "F": "1s2 2s2 2p5", "Ne": "1s2 2s2 2p6"}


def ladder(lo, hi, M):
    return np.exp(np.linspace(lo, hi, M))


def functions(x, ls, kind, M, Me):
    out, p = {}, 0
    for l in ls:
        f = [STOFunction(l + 1, l, z, "in" if kind == "sep" else "all") for z in ladder(x[p], x[p + 1], M)]
        p += 2
        if kind == "sep":
            f += [STOFunction(l + 1, l, z, "out") for z in ladder(x[p], x[p + 1], Me)]
            p += 2
        out[l] = f
    return out


def optimize(grid, shells, E, kind, M, Me=0, maxfev=700):
    ls = sorted({l for _, l, _ in shells})
    Z = grid.Z
    state = {"C": None}

    def fun(x):
        p = 0
        for _ in range(len(x) // 2):
            if not (np.log(0.02) < x[p] < x[p + 1] - 0.2 and x[p + 1] < np.log(12 * Z)):
                return 1e3
            p += 2
        try:
            r = scf(BasisOps(grid, functions(x, ls, kind, M, Me)), shells, E, maxit=60, tol=1e-9, rtol=1e-6)
        except (np.linalg.LinAlgError, ValueError):
            return 1e3
        return r["E"] if r["conv"] else 1e3

    best = None
    kap = np.sqrt(2 * (grid.V0 + 0.5))
    for lo, hi in ((0.5, 2.0), (1.0, 1.3)):
        x0 = []
        for l in ls:
            x0 += [np.log(lo), np.log(hi * Z if l == 0 else 0.8 * hi * Z)]
            if kind == "sep":
                x0 += [np.log(0.8 * kap), np.log(3.0 * kap)]
        s = np.vstack([x0] + [np.array(x0) + d for d in 0.35 * np.eye(len(x0))])
        r = minimize(fun, x0, method="Nelder-Mead",
                     options=dict(maxfev=maxfev, xatol=1e-3, fatol=1e-7, initial_simplex=s, adaptive=True))
        if best is None or r.fun < best.fun:
            best = r
    return best.fun, best.x


BASES = [("global", 5, 0), ("global", 10, 0), ("global", 14, 0), ("sep", 5, 5), ("sep", 8, 4)]


def job(a):
    s, V0, Rc = a
    g = FEDVR(ATOMS[s], Rc, V0, n=14)
    sh = parse_config(GROUND[s])
    E = eav_expression(sh)
    ref = scf(g, sh, E)["E"]
    rows = []
    for kind, M, Me in BASES:
        e, x = optimize(g, sh, E, kind, M, Me)
        rows.append(dict(atomo=s, V0=V0, Rc=Rc, base=f"{kind}{M}" + (f"+{Me}" if Me else ""), E=e, E_HF=ref,
                         error_mHa=1e3 * (e - ref), exponentes=" ".join(f"{t:.4f}" for t in np.exp(x))))
    return rows


if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = [(s, V, R) for s in GROUND for V in (1.0, 5.0) for R in (1.0, 2.0, 4.0)]
    if len(sys.argv) > 3:
        jobs = [(s, 5.0, 2.0) for s in sys.argv[3].split(",")]
    with open(sys.argv[1], "w", newline="") as f:
        w = None
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p:
            for rows in p.imap_unordered(job, jobs):
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
                w.writerows(rows); f.flush()
                print(rows[0]["atomo"], rows[0]["V0"], rows[0]["Rc"],
                      "  ".join(f"{r['base']}:{r['error_mHa']:.3f}" for r in rows), flush=True)
