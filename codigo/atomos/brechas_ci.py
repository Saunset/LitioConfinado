"""Correlated gaps used in the English article.

Usage: python brechas_ci.py free|wall OUT.csv [processes]
  free: excitation energies of the free atoms, compared with NIST (averaged over J)
  wall: gap between the two lowest states at heights where no change of configuration is expected
Li: all-electron CI. Be, B, C: valence CI with natural orbitals (l <= 3) plus core correction. O, F: all-electron CCSD(T).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")          # un hilo por proceso; antes de cargar numpy

import csv
import sys
from multiprocessing import Pool

from cc_abierta import energia_cc
from ci_naturales import energia_nat
from ci_valencia import NUCLEO, NUCLEO_CHICO, energia, energia_todo, energia_total
from radios_cc import BASE
from radios_ci import N

# (ground, excited, NIST in mHa)
FREE = [("Li 2Se", "Li 2Po", 67.9), ("Be 1S", "Be 3Po", 100.1), ("B 2Po", "B 4Pe", 131.5), ("C 3Pe", "C 5So", 153.6)]
# (ground, excited, V0, Rc)
WALL = [("Be 1S", "Be 3Po", 1.0, R) for R in (1.2, 1.3, 1.4, 1.5, 1.6)] + [("B 2Po", "B 4Pe", 1.0, R) for R in (1.0, 1.1, 1.2, 1.3, 1.4)] + \
       [("C 3Pe", "C 5So", 1.0, R) for R in (0.8, 0.9, 1.0, 1.1)] + \
       [("O 3Pe", "O 3Po", 5.0, R) for R in (0.55, 0.6, 0.65, 0.7, 0.75)] + \
       [("F 2Po", "F 2Se", 5.0, R) for R in (0.5, 0.55, 0.6)]       # O and F: 2 processes at most in 15 GB


def core(a, b, Rc, V0, bas):
    return sum(q * (energia_todo(s, Rc, V0, **bas) - energia(s, Rc, V0, **bas)) for q, s in ((1, b), (-1, a)))


def gap(a, b, Rc, V0, bas):
    """(valence, core)"""
    if a[0] in "OF":
        v, t = (energia_cc(b, Rc, V0, BASE["fuera"], nucleo=n) - energia_cc(a, Rc, V0, BASE["fuera"], nucleo=n) for n in (False, True))
        return v, t - v
    if a.startswith("Li"):
        return energia_total(b, Rc, V0) - energia_total(a, Rc, V0), 0.0
    n = N[a.split()[0]]
    return energia_nat(b, Rc, V0, n) - energia_nat(a, Rc, V0, n), core(a, b, Rc, V0, bas)


def one(t):
    a, b = t[:2]
    if len(t) == 4:
        v, c = gap(a, b, t[3], t[2], NUCLEO_CHICO)
        d = dict(V0=t[2], Rc=t[3])
    else:
        v, c = gap(a, b, None, 0.0, NUCLEO)
        d = dict(NIST_mHa=t[2])
    return dict(ground=a, excited=b, valence_mHa=v * 1e3, core_mHa=c * 1e3, total_mHa=(v + c) * 1e3, **d)


if __name__ == "__main__":
    jobs = FREE if sys.argv[1] == "free" else WALL
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 3) as p, open(sys.argv[2], "w", newline="") as f:
        w = None
        for d in p.imap_unordered(one, jobs, chunksize=1):
            if w is None:
                w = csv.DictWriter(f, fieldnames=d); w.writeheader()
            w.writerow(d); f.flush(); print(d, flush=True)
