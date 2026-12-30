"""
Barrido en R_c con elementos finitos (sin funciones base) para las lineas de las
Figuras 4.4, 4.7, 4.10 y 4.11 de la tesis. Uso:

    python barrido_ef.py 5                 # escribe ../../datos/elementos_finitos/ef_V0_5.csv
    python barrido_ef.py 5 --Rc 2 3 --salida prueba.csv

Los 96 radios van de 0.55 a 15 u.a. Tarda unos 5 minutos por barrera.
"""
import argparse
import csv
import os

import numpy as np

from gridhf import Grid, scf
from props import props

AQUI = os.path.dirname(os.path.abspath(__file__))
RADIOS = np.unique(np.round(np.concatenate([
    np.arange(.55, 3.01, .05), np.arange(3.1, 5.01, .1), np.arange(5.25, 8.1, .25),
    np.arange(8.5, 15.1, .5)]), 4))
# columna del CSV -> (configuracion, clave de props); 0 = 1s^2 2s, 1 = 1s^2 2p
COLUMNAS = {
    "E_2s": (0, "E"), "E_2p": (1, "E"),
    "eps1s_2s": (0, "e1"), "eps2s": (0, "e2"), "eps1s_2p": (1, "e1"), "eps2p": (1, "e2"),
    "r_1s_2s": (0, "r1"), "r_val_2s": (0, "r2"), "r_val_2p": (1, "r2"),
    "Pout_1s_2s": (0, "pout1"), "Pout_val_2s": (0, "pout2"), "Pout_val_2p": (1, "pout2"),
    "rho_Rc_2s": (0, "rhoRc"), "rho_Rc_2p": (1, "rhoRc"),
    "S_1s_2s": (0, "Sr_1s"), "S_val_2s": (0, "Sr_nl"), "S_val_2p": (1, "Sr_nl"),
    "Sp_1s_2s": (0, "Sp_1s"), "Sp_val_2s": (0, "Sp_nl"), "Sp_val_2p": (1, "Sp_nl"),
    "Sr_tot_2s": (0, "Sr_tot"), "Sp_tot_2s": (0, "Sp_tot"),
    "Sr_tot_2p": (1, "Sr_tot"), "Sp_tot_2p": (1, "Sp_tot"),
}


def fila(Rc, V0):
    g = Grid(Rc, V0, rmax=80)
    res = []
    for l in (0, 1):
        s = scf(g, l)
        if not s["conv"]:
            raise RuntimeError(f"el SCF no convergio en Rc = {Rc:g}, V0 = {V0:g}, l = {l}")
        res.append(props(g, s))
    return {"Rc": f"{Rc:g}", "V0": f"{V0:g}", **{c: f"{res[i][k]:.10g}" for c, (i, k) in COLUMNAS.items()}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("V0", type=float)
    ap.add_argument("--Rc", type=float, nargs="+", default=RADIOS)
    ap.add_argument("--salida")
    a = ap.parse_args()
    salida = a.salida or os.path.join(AQUI, "..", "..", "datos", "elementos_finitos", f"ef_V0_{a.V0:g}.csv")
    filas = [fila(R, a.V0) for R in a.Rc]
    with open(salida, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(filas)
    print(len(filas), "radios en", salida)
