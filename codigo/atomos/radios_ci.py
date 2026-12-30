"""Radios de cambio de Be, B y C con FCI de valencia en orbitales naturales (s, p, d, f) y correccion del nucleo.

La raiz de E(adentro) - E(afuera) sale de una recta entre dos radios vecinos.
Uso: python radios_ci.py SALIDA.csv [procesos] [atomos] [V0]
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")          # un hilo por proceso; antes de cargar numpy

import csv
import sys
from multiprocessing import Pool

from ci_naturales import energia_nat
from ci_valencia import NUCLEO, NUCLEO_CHICO, energia, energia_todo

N = {"Be": (5, 5, 4, 2), "B": (5, 5, 4, 2), "C": (4, 4, 3, 2)}
CASOS = [("Be 1S", "Be 3Po", 5.0, (0.64, 0.655)), ("Be 3Po", "Be 3Pe", 5.0, (0.68, 0.70)), ("Be 3Pe", "Be 1S", 5.0, (1.84, 1.87)),
         ("Be 3Pe", "Be 3Po", 5.0, (1.84, 1.87)), ("Be 3Pe", "Be 1S", None, (2.18, 2.21)), ("Be 3Pe", "Be 3Po", None, (2.18, 2.21)),
         ("B 2Po", "B 4Pe", 5.0, (0.56, 0.58)), ("B 4Pe", "B 4So", 5.0, (0.65, 0.67)), ("B 4So", "B 4Pe", 5.0, (1.33, 1.36)),
         ("B 4Pe", "B 2Po", 5.0, (1.70, 1.73)), ("B 4So", "B 4Pe", None, (1.69, 1.72)), ("B 4Pe", "B 2Po", None, (2.04, 2.07)),
         ("C 3Pe", "C 5So", 5.0, (0.495, 0.51)), ("C 5So", "C 3Pe", 5.0, (1.53, 1.57)), ("C 3Pe", "C 5So", None, (1.27, 1.29)),
         ("C 5So", "C 3Pe", None, (1.87, 1.91))]


def punto(t):
    e, R, V0, nuc = t
    if nuc:                                       # todos los electrones - 1s congelado, en la base de nucleo
        b = NUCLEO if V0 is None or R >= 1 else NUCLEO_CHICO
        x = energia_todo(e, R, V0, **b) - energia(e, R, V0, **b)
    else:
        x = energia_nat(e, R, V0, N[e.split()[0]])
    print(*t, x, flush=True)
    return t, x


def raiz(g, x):
    return x[0] - g[0] * (x[1] - x[0]) / (g[1] - g[0])


if __name__ == "__main__":
    casos = [c for c in CASOS if len(sys.argv) < 4 or c[0].split()[0] in sys.argv[3].split(",")
             if len(sys.argv) < 5 or str(c[2]) == sys.argv[4]]
    P = list(dict.fromkeys((e, R, c[2], n) for c in casos for n in (0, 1) for R in c[3] for e in c[:2]))
    E = {}
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p, open(sys.argv[1], "w", newline="") as f:
        w = csv.writer(f); w.writerow("atomo V0 adentro afuera R_valencia nucleo_mHa R_cruce".split())
        falta = list(casos)
        for t, x in p.imap_unordered(punto, P, chunksize=1):
            E[t] = x
            for c in list(falta):
                a, b, V0, R = c
                if not all((e, r, V0, n) in E for e in (a, b) for r in R for n in (0, 1)):
                    continue
                falta.remove(c)
                g = [E[a, r, V0, 0] - E[b, r, V0, 0] for r in R]
                n = [E[a, r, V0, 1] - E[b, r, V0, 1] for r in R]
                fila = [a.split()[0], "inf" if V0 is None else V0, a, b, raiz(g, R), n[0] * 1e3, raiz([u + v for u, v in zip(g, n)], R)]
                w.writerow(fila); f.flush(); print("listo", fila, flush=True)
