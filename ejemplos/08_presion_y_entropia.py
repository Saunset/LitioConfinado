"""Lección 8. Presión sobre la pared por dos caminos, y las entropías del orbital 1s."""
import importlib

import numpy as np
from scipy.integrate import trapezoid

resuelve = importlib.import_module("07_sin_base").resuelve


def presiones(Rc, V0, d=0.05, h=0.0025):
    _, r, u = resuelve(Rc, V0, h)
    densidad = u[round(Rc / h) - 1]**2 / (4 * np.pi * Rc**2)
    derivada = (resuelve(Rc + d, V0, h)[0] - resuelve(Rc - d, V0, h)[0]) / (2 * d)
    return V0 * densidad, -derivada / (4 * np.pi * Rc**2)


def entropia(densidad, x):
    f = np.where(densidad > 0, -densidad * np.log(np.maximum(densidad, 1e-300)), 0)
    return trapezoid(4 * np.pi * x**2 * f, x)


if __name__ == "__main__":
    print("V0 = 5        V0*rho(Rc)    -dE/dRc/(4 pi Rc^2)")
    for Rc in (1.0, 0.5):
        p1, p2 = presiones(Rc, 5.0)
        print(f"Rc = {Rc:3.1f}   {p1:12.6f}   {p2:12.6f}")
        assert abs(p1 / p2 - 1) < 0.03

    print("\nOrbital 1s con exponente Z:   S_r       S_p      suma")
    for Z in (1.0, 3.0):
        x = np.logspace(-6, 3, 40001)
        Sr = entropia(Z**3 / np.pi * np.exp(-2 * Z * x), x)
        Sp = entropia(8 * Z**5 / (np.pi**2 * (Z**2 + x**2)**4), x)
        print(f"Z = {Z:3.1f}                  {Sr:8.4f}  {Sp:8.4f}  {Sr + Sp:8.4f}")
        assert abs(Sr + Sp - (np.log(32 * np.pi**3) - 1 / 3)) < 1e-4
    print(f"Cota 3(1 + ln pi)                            {3 * (1 + np.log(np.pi)):.4f}")
