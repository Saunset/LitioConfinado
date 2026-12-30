"""
Cambio de cada parte de E_av(1s^2 2s) respecto a R_c = 15 u.a. con V0 = 5 (tabla de la
Seccion 4.2 de la tesis): cinetica, atraccion nuclear, repulsion y barrera. Usa los
exponentes guardados en el CSV, sin volver a optimizar.

    python partes_energia.py [../datos/litio_V0_5.csv]
"""
import os
import sys

import numpy as np

from litio_confinado_hf import Basis, load_csv, scf_eav

RUTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datos", "litio_V0_5.csv")


def partes(fila):
    """(cinetica, nuclear, repulsion, barrera, total) en Hartree."""
    B = Basis([float(z) for z in fila["zeta_2s"].split()], [3.0, 2.0, 1.2, 0.7, 0.3])
    s = scf_eav(B, fila["Rc"], fila["V0"], "2s")
    e = lambda M: 2 * s["c1"] @ M @ s["c1"] + s["c2"] @ M @ s["c2"]
    T, Vn, Vc = e(s["T"]), e(s["Vn"]), e(s["Vc"])
    return np.array([T, Vn, s["E"] - T - Vn - Vc, Vc, s["E"]])


if __name__ == "__main__":
    P = {f["Rc"]: partes(f) for f in load_csv(sys.argv[1] if len(sys.argv) > 1 else RUTA)}
    print("   Rc  Cinetica   Nuclear Repulsion   Barrera     Total   (Hartree, respecto a Rc = 15)")
    for R in (4., 3., 2., 1.25, 1., .8):
        print(f"{R:5g}" + "".join(f"{x:10.2f}" for x in P[R] - P[15.]))
