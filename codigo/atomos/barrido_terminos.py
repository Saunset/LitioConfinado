"""Barrido en Rc de configuraciones y terminos (limite HF, FE-DVR) y radios de cruce.

Uso: python barrido_terminos.py barrido SALIDA.csv [procesos]
     python barrido_terminos.py cruces  SALIDA.csv CRUCES.csv [procesos]
"""
import csv
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import brentq, minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_general import ATOMS, FEDVR, energy_expression, parse_config, scf

# None = energia media de la configuracion. No se incluye la media de 1s2s en He: contiene al 1S, que
# puede bajar hacia 1s2 al rotar 1s con 2s, y el SCF salta entre soluciones que no son ese estado.
STATES = {
    "He": [("1s2", ["1S"]), ("1s1 2s1", ["3S"]), ("1s1 2p1", [None, "3P", "1P"])],
    "Li": [("1s2 2s1", ["2S"]), ("1s2 2p1", ["2P"])],
    "Be": [("1s2 2s2", ["1S"]), ("1s2 2s1 2p1", [None, "3P", "1P"]), ("1s2 2p2", [None, "3P", "1D", "1S"])],
    "B": [("1s2 2s2 2p1", ["2P"]), ("1s2 2s1 2p2", [None, "4P", "2D", "2S", "2P"]), ("1s2 2p3", [None, "4S"])],
    "C": [("1s2 2s2 2p2", [None, "3P", "1D", "1S"]), ("1s2 2s1 2p3", [None, "5S", "3D", "3P"]), ("1s2 2p4", [None, "3P"])],
    "N": [("1s2 2s2 2p3", [None, "4S", "2D", "2P"]), ("1s2 2s1 2p4", [None, "4P"]), ("1s2 2p5", ["2P"])],
    "O": [("1s2 2s2 2p4", [None, "3P", "1D", "1S"]), ("1s2 2s1 2p5", [None, "3P", "1P"]), ("1s2 2p6", ["1S"])],
    "F": [("1s2 2s2 2p5", ["2P"]), ("1s2 2s1 2p6", ["2S"])],
    "Ne": [("1s2 2s2 2p6", ["1S"]), ("1s2 2s2 2p5 3s1", [None, "3P", "1P"])],
}
RC = np.unique(np.round(np.concatenate([[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5], np.arange(0.6, 3.01, 0.1),
                                        np.arange(3.25, 5.01, 0.25), [5.5, 6, 7, 8, 10]]), 4))
GPA = 29421.02648


def solve_all(a):
    s, V0, Rc = a
    g = FEDVR(ATOMS[s], Rc, V0, n=14)
    out = []
    for cfg, terms in STATES[s]:
        sh = parse_config(cfg)
        for t in terms:
            r = scf(g, sh, energy_expression(sh, t))
            C, nel = r["C"], sum(w for *_, w in sh)
            row = dict(atomo=s, V0=V0, Rc=Rc if Rc else "inf", config=cfg, termino=t or "media", E=r["E"], conv=r["conv"],
                       Pout=sum(w * g.P_out(c) for (_, _, w), c in zip(sh, C)) / nel if Rc else 0.0,
                       P_GPa=(V0 * sum(w * g.P_wall2(c) for (_, _, w), c in zip(sh, C)) / (4 * np.pi * Rc ** 2) * GPA) if Rc else 0.0)
            for (n, l, w), c, e in zip(sh, C, r["eps"]):
                u = c / g.sw
                m = np.abs(u) > 1e-2 * np.abs(u).max()      # ignora las colas de intercambio
                row[f"eps_{n}{'spd'[l]}"] = e
                row[f"r_{n}{'spd'[l]}"] = g.r_mean(c)
                row[f"nodos_{n}{'spd'[l]}"] = int(np.sum(np.diff(np.sign(u[m])) != 0))
            out.append(row)
    return out


def cruces_de(ener, estados, R, xtol=1e-6, memo=None):
    """Radios donde cambia el estado de menor energia. ener(estado, Rc) -> E.

    R es la malla inicial. Si en un cruce A|B hay un tercer estado mas bajo, el intervalo se
    divide ahi. Tambien se revisan los minimos locales de la brecha entre el primero y los
    demas, para no perder una ventana mas angosta que el paso de la malla. memo: energias ya conocidas {(estado, Rc): E}."""
    memo = dict(memo or {})

    def e(s, x):
        if (s, x) not in memo:
            memo[s, x] = ener(s, x)
        return memo[s, x]

    def low(x):
        return min(estados, key=lambda s: e(s, x))
    R = [float(x) for x in R]
    extra = []
    for i in range(1, len(R) - 1):
        A = low(R[i])
        if not (low(R[i - 1]) == A == low(R[i + 1])):
            continue
        for B in estados:
            g = [e(B, x) - e(A, x) for x in R[i - 1:i + 2]]
            if B != A and g[1] <= min(g[0], g[2]) and g[1] < 2 * (max(g[0], g[2]) - g[1]):
                x = float(minimize_scalar(lambda t: e(B, t) - e(A, t), bounds=(R[i - 1], R[i + 1]), method="bounded",
                                          options=dict(xatol=1e-3)).x)
                if low(x) != A:
                    extra.append(x)
    R = sorted({*R, *extra})

    def refina(a, b):
        A, B = low(a), low(b)
        if A == B:
            return []
        x = brentq(lambda t: e(A, t) - e(B, t), a, b, xtol=xtol)
        C = low(x)
        if C in (A, B) or min(e(A, x), e(B, x)) - e(C, x) < 1e-8:
            return [(x, A, B)]
        return refina(a, x) + refina(x, b)
    return [c for a, b in zip(R, R[1:]) for c in refina(a, b)]


def cross(a):
    s, V0, est, R, memo = a

    def ener(st, Rc):
        sh = parse_config(st[0])
        r = scf(FEDVR(ATOMS[s], Rc, V0, n=14), sh, energy_expression(sh, st[1]))
        if not r["conv"]:
            print("no converge", s, V0, st, Rc, flush=True)
        return r["E"]
    return [(s, V0, *c) for c in cruces_de(ener, est, R, memo=memo)]


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    from multiprocessing import Pool
    if sys.argv[1] == "barrido":
        jobs = [(s, 0.0, None) for s in STATES] + [(s, V, float(R)) for s in STATES for V in (1.0, 5.0) for R in RC]
        with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as p:
            rows = [r for x in p.imap(solve_all, jobs, chunksize=4) for r in x]
        _write(sys.argv[2], rows)
        print(len(rows), "sin converger:", [(r["atomo"], r["V0"], r["Rc"], r["config"], r["termino"]) for r in rows if not r["conv"]])
    else:
        memo = {}
        for r in csv.DictReader(open(sys.argv[2])):
            if r["Rc"] != "inf" and r["termino"] != "media":
                memo.setdefault((r["atomo"], float(r["V0"])), {})[(r["config"], r["termino"]), float(r["Rc"])] = float(r["E"])
        jobs = [(s, V, sorted({e for e, _ in m}), sorted({x for _, x in m}), m) for (s, V), m in memo.items()]
        with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 4) as p:
            res = [r for x in p.imap(cross, jobs, chunksize=1) for r in x]
        rows = [dict(atomo=s, V0=V, R_cruce=x, estado_menor_Rc=" ".join(A), estado_mayor_Rc=" ".join(B)) for s, V, x, A, B in res]
        _write(sys.argv[3], rows)
        for r in rows:
            print(r)
