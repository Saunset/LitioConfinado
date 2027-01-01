"""Lección 6. 1s^2 2p con una función por orbital: solo quedan dos exponentes."""
import numpy as np
from scipy.optimize import minimize


def energia(z, Rc, V0):
    a, b = z                                              # a: exponente 1s,  b: exponente 2p
    x, y = a * Rc, b * Rc
    F0 = a * b * (a**4 + 5*a**3*b + 10*a**2*b**2 + 10*a*b**3 + 2*b**4) / (2 * (a + b)**5)
    G1 = 28 * a**3 * b**5 / (a + b)**7
    pared_s = V0 * np.exp(-2*x) * (1 + 2*x + 2*x**2)
    pared_p = V0 * np.exp(-2*y) * (1 + 2*y + 2*y**2 + 4*y**3/3 + 2*y**4/3)
    return (2 * (a**2/2 - 3*a + pared_s) + (b**2/2 - 1.5*b + pared_p)   # 2 I_1s + I_2p
            + 5*a/8 + 2*F0 - G1/3)


def minimo(Rc, V0):
    r = minimize(energia, [2.7, 1.0], args=(Rc, V0), method="Nelder-Mead",
                 options=dict(xatol=1e-9, fatol=1e-13))
    return r.x, r.fun


if __name__ == "__main__":
    print("  V0   Rc    zeta_1s   zeta_2p        E")
    for V0, Rc, ref in ((0, 50, -7.350396), (1, 2, -6.696732), (5, 2, -5.971086)):
        (a, b), E = minimo(Rc, V0)
        print(f"{V0:4d} {Rc:4d}   {a:8.4f}  {b:8.4f}   {E:10.6f}")
        assert abs(E - ref) < 2e-6
