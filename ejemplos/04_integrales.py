"""Lección 4. Las fórmulas cerradas de las integrales contra la integral numérica."""
import numpy as np
from scipy.integrate import quad

z1, z2, z3, z4 = 2.7, 1.1, 0.9, 0.5                        # cuatro exponentes cualesquiera
Rc, V0 = 2.0, 5.0


def s(z, r):                                              # parte radial, tipo s (n = 1)
    return 2 * z**1.5 * np.exp(-z * r)


def traslape(a, b):
    return 8 * (a * b)**1.5 / (a + b)**3


def confinamiento(a, b):
    A = a + b
    return 4 * (a * b)**1.5 * V0 * np.exp(-A * Rc) * (Rc**2 / A + 2 * Rc / A**2 + 2 / A**3)


def R0(a, b, c, d):
    """Repulsión entre la densidad a*b del electrón 1 y la c*d del electrón 2."""
    A, B = a + b, c + d
    return 32 * (a * b * c * d)**1.5 * (A**2 + 3 * A * B + B**2) / (A**2 * B**2 * (A + B)**3)


def R0_numerica(a, b, c, d):
    def potencial(r):                                     # 1/r_mayor partido en r1 < r y r1 > r
        adentro = quad(lambda t: s(a, t) * s(b, t) * t**2, 0, r)[0] / r
        afuera = quad(lambda t: s(a, t) * s(b, t) * t, r, np.inf)[0]
        return adentro + afuera
    return quad(lambda r: s(c, r) * s(d, r) * r**2 * potencial(r), 0, np.inf)[0]


if __name__ == "__main__":
    filas = [
        ("traslape", traslape(z1, z2), quad(lambda r: s(z1, r) * s(z2, r) * r**2, 0, np.inf)[0]),
        ("confinamiento", confinamiento(z1, z2),
         V0 * quad(lambda r: s(z1, r) * s(z2, r) * r**2, Rc, np.inf)[0]),
        ("repulsión R0", R0(z1, z2, z3, z4), R0_numerica(z1, z2, z3, z4)),
    ]
    print("                  fórmula        numérica")
    for nombre, f, n in filas:
        print(f"{nombre:14s} {f:12.9f}   {n:12.9f}")
        assert abs(f - n) < 1e-8
    assert abs(R0(3, 3, 3, 3) - 5 / 8 * 3) < 1e-12         # F0(1s,1s) = 5 zeta / 8
