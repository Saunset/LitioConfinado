"""Radios de cambio de N, O y F con CCSD(T), todos los electrones, y separaciones minimas donde no hay cambio.

En los estados 2p^5 2P (N) y 2p^6 1S (O), que se mezclan con 2s^2, se suma la diferencia FCI - CCSD(T) de valencia
en una base chica.  Uso: python radios_cc.py SALIDA.csv [procesos]
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")          # un hilo por proceso; antes de cargar numpy

import csv
import sys
from multiprocessing import Pool

from cc_abierta import DET, energia_cc
from ci_valencia import Valencia

BASE = {"dura": dict(n_in=(8, 7, 5, 3), n_out=(1, 1, 1, 1), apretar=1.3),
        "dentro": dict(n_in=(7, 6, 4, 2), n_out=(2, 2, 1, 1), apretar=1.3),
        "fuera": dict(n_in=(5, 5, 3, 1), n_out=(1, 1, 1, 1), n_glob=(4, 4, 3, 2), apretar=1.3)}
CHICA = dict(n_in=(4, 4, 1), n_out=(1, 1, 1))
FCI = {"N 2Po": ((3, 2), 5), "O 1Se": ((3, 3), 0)}
CASOS = [("N 4So", "N 4Pe", 5.0, (0.625, 0.645), "fuera"), ("N 4Pe", "N 4So", 5.0, (0.845, 0.865), "fuera"),
         ("N 2Po", "N 4Pe", None, (1.14, 1.18), "dura"), ("N 4Pe", "N 4So", None, (1.28, 1.30), "dura"),
         ("O 1Se", "O 3Pe", None, (1.10, 1.13), "dura"), ("O 3Po", "O 3Pe", None, (1.09, 1.12), "dura"),
         ("F 2Se", "F 2Po", None, (0.96, 0.98), "dura")]


def punto(t):
    e, R, V0, b, nuc = t
    x = energia_cc(e, R, V0, BASE[b], nucleo=nuc)
    if e in FCI:
        a, c, term = DET[e][:3]
        v = Valencia(a, R, V0, c, term, **CHICA)
        f, ok = v.fci(*FCI[e])
        d = f - energia_cc(e, R, V0, CHICA)
        print("FCI - CC", e, R, round(d * 1e3, 2), "mHa", ok, flush=True)
        x += d
    print(*t, x, flush=True)
    return t, x


def raiz(g, x):
    return x[0] - g[0] * (x[1] - x[0]) / (g[1] - g[0])


if __name__ == "__main__":
    P = list(dict.fromkeys((e, R, c[2], c[4], n) for c in CASOS for n in (False, True) for R in c[3] for e in c[:2]))
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p:
        E = dict(p.imap_unordered(punto, P, chunksize=1))
    with open(sys.argv[1], "w", newline="") as f:
        w = csv.writer(f); w.writerow("atomo V0 adentro afuera R_valencia nucleo_mHa R_cruce".split())
        for a, b, V0, R, base in CASOS:
            v, t = ([E[a, r, V0, base, n] - E[b, r, V0, base, n] for r in R] for n in (False, True))
            fila = [a.split()[0], "inf" if V0 is None else V0, a, b, raiz(v, R), (t[0] - v[0]) * 1e3, raiz(t, R)]
            w.writerow(fila); print("listo", fila, [round(z * 1e3, 2) for z in v + t], flush=True)
