"""Dos detalles de Rodriguez-Bautista et al. (2018): los renglones de N con pared impenetrable y los de Ne en "Rc = 0.7".

Uso: python comparar_rodriguez_dura.py SALIDA.csv
"""
import csv
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

from hf_general import ATOMS, FEDVR, energy_expression, parse_config, scf
from pared_dura import energia

N = {0.8: -6.3875, 1.0: -28.8251, 2.0: -52.1568}
NE = {0.0: -116.1346, 0.5: -114.6102}

rows = []
for R, e in N.items():
    for cfg, t in (("1s2 2s2 2p3", "4S"), ("1s2 2s1 2p4", "4P")):
        rows.append(dict(atomo="N", U0="inf", Rc=R, estado=f"{cfg} {t}", E_pub=e, E=energia("N", cfg, t, R)))
sh = parse_config("1s2 2s2 2p6"); ex = energy_expression(sh, None)
for R in (0.7, 0.718):
    C = None
    for u in (20, 10, 5, 2.5, 1.2, 0.5, 0.2, 0.0):
        r = scf(FEDVR(ATOMS["Ne"], R, u, n=12, nuc_out=False, ee_out="alguno"), sh, ex, guess=C); C = r["C"]
        if u in NE:
            rows.append(dict(atomo="Ne", U0=u, Rc=R, estado="1s2 2s2 2p6 1S", E_pub=NE[u], E=r["E"]))
with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
for r in rows:
    print(*r.values(), f"dif {(r['E_pub'] - r['E']) * 1e3:.2f} mHa")
