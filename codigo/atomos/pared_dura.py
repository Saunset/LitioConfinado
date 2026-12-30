"""Pared impenetrable (limite V0 -> infinito): energias de C(3P) frente a Ludena (1978) y radios de cruce.

Uso: python pared_dura.py SALIDA_C.csv SALIDA_CRUCES.csv [procesos]
"""
import csv
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from barrido_terminos import STATES, cruces_de
from hf_general import ATOMS, FEDVR, energy_expression, parse_config, scf

# E_HF de E. V. Ludena, J. Chem. Phys. 69, 1770 (1978), citados en Ruiz Cervantes (2025), Tabla 12
LUDENA_C = {5.0: -37.6681, 4.5: -37.6478, 4.0: -37.6031, 3.5: -37.5005, 3.0: -37.2570, 2.5: -36.6548, 2.4: -36.4498,
            2.3: -36.2002, 2.2: -35.8954, 2.0: -35.0588, 1.5: -30.2169, 1.0: -10.9178, 0.9: -1.3731}


def energia(s, cfg, t, R, n=14):
    sh = parse_config(cfg)
    r = scf(FEDVR(ATOMS[s], rmax=R, n=n), sh, energy_expression(sh, t))
    if not r["conv"]:
        print("no converge", s, cfg, t, R)
    return r["E"]


def cruces(s):
    """Cambios del termino de menor energia al variar el radio de la pared, 0.5 <= R <= 6."""
    est = [(c, t) for c, ts in STATES[s] for t in ts if t]
    return [dict(atomo=s, R_cruce=x, estado_menor_R=" ".join(a), estado_mayor_R=" ".join(b))
            for x, a, b in cruces_de(lambda e, R: energia(s, *e, R), est, np.arange(0.5, 6.01, 0.25))]


def fila_c(R):
    e = energia("C", "1s2 2s2 2p2", "3P", R)
    return dict(R=R, E_HF=e, E_Ludena=LUDENA_C[R], dif_mHa=(LUDENA_C[R] - e) * 1e3)


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as p:
        C = p.map(fila_c, LUDENA_C); X = [r for x in p.map(cruces, list(STATES), chunksize=1) for r in x]
    for path, rows in ((sys.argv[1], C), (sys.argv[2], X)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
        for r in rows:
            print(r)
