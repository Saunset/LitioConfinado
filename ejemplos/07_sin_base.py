"""Lección 7. El electrón de la lección 1, ahora sin función de prueba.

Resuelve -u''/2 + (-3/r + Vc) u = E u en puntos separados por h, con la pared en un punto.
"""
import importlib

import numpy as np
from scipy.linalg import eigh_tridiagonal

una_funcion = importlib.import_module("01_un_electron").minimo


def resuelve(Rc, V0, h=0.005, Z=3.0):
    rmax = Rc + 8.0
    N = round(rmax / h)
    r = h * np.arange(1, N)
    V = -Z / r + np.where(r > Rc + h / 2, V0, 0.0)
    V[round(Rc / h) - 1] = -Z / Rc + V0 / 2               # en la pared, el promedio de los dos lados
    E, u = eigh_tridiagonal(1 / h**2 + V, np.full(N - 2, -0.5 / h**2),
                            select="i", select_range=(0, 0))
    u = u[:, 0] / np.sqrt(h)
    return E[0], r, u


if __name__ == "__main__":
    print("V0 = 5\n  Rc    una función     sin base     diferencia")
    for Rc in (2.0, 1.0, 0.5, 0.3):
        E1 = una_funcion(Rc, 5.0)[1]
        # el error es proporcional a h^2: con dos pasos se elimina
        E2 = (4 * resuelve(Rc, 5.0, 0.0025)[0] - resuelve(Rc, 5.0, 0.005)[0]) / 3
        print(f"{Rc:4.1f}   {E1:11.6f}  {E2:11.6f}   {E1 - E2:10.6f}")
        assert E1 > E2 - 1e-5                             # principio variacional
