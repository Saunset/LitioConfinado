"""
Radios donde E(1s^2 2p) = E(1s^2 2s) en el limite de Hartree-Fock (Seccion 4.7 de la
tesis). Entre los dos cruces, 1s^2 2p es la configuracion de menor energia.

    python cruces.py          # V0 = 5 y V0 = 1, unos segundos por cruce
"""
from scipy.optimize import brentq

from gridhf import Grid, scf


def dE(Rc, V0):
    g = Grid(Rc, V0)
    a, b = scf(g, 0), scf(g, 1)
    assert a["conv"] and b["conv"], (Rc, V0)
    return b["E"] - a["E"]


if __name__ == "__main__":
    # intervalos que encierran cada cruce
    for V0, chico, grande in ((5., (.70, .80), (2.6, 2.9)), (1., (1.45, 1.60), (2.1, 2.3))):
        R1, R2 = (brentq(dE, *x, args=(V0,), xtol=1e-6) for x in (chico, grande))
        print(f"V0 = {V0:g}: 1s^2 2p tiene menor energia para {R1:.3f} < Rc < {R2:.3f} u.a.", flush=True)
