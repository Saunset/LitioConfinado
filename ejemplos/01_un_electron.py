"""Lección 1. Un electrón (Li2+) dentro de la cavidad, con una sola función de prueba.

E(zeta) = zeta^2/2 - 3 zeta + V0 e^(-2x) (1 + 2x + 2x^2),   x = zeta Rc
"""
import numpy as np
from scipy.optimize import minimize_scalar


def energia(zeta, Rc, V0, Z=3.0):
    x = zeta * Rc
    return zeta**2 / 2 - Z * zeta + V0 * np.exp(-2 * x) * (1 + 2 * x + 2 * x**2)


def minimo(Rc, V0):
    r = minimize_scalar(energia, bounds=(0.5, 20), args=(Rc, V0), method="bounded",
                        options=dict(xatol=1e-10))
    return r.x, r.fun


if __name__ == "__main__":
    print("V0 = 5 Hartree\n  Rc     zeta        E")
    for Rc in (10.0, 2.0, 1.0, 0.5, 0.3):
        z, E = minimo(Rc, 5.0)
        print(f"{Rc:5.1f}  {z:7.4f}  {E:10.6f}")
    z, E = minimo(10.0, 5.0)
    assert abs(z - 3) < 1e-5 and abs(E + 4.5) < 1e-8      # ion libre: zeta = Z, E = -Z^2/2
