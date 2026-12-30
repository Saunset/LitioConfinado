"""
Pruebas del programa de elementos finitos. Termina con codigo 0 si todas pasan.

    python pruebas_ef.py      # alrededor de un minuto
"""
import json
import os
import sys

import numpy as np

from gridhf import Grid, scf
from props import PG, Sp, Sr, ft, props

AQUI = os.path.dirname(os.path.abspath(__file__))
fallas = 0


def revisa(nombre, valor, esperado, tol):
    global fallas
    ok = abs(valor - esperado) <= tol
    fallas += not ok
    print(f"  [{'OK' if ok else 'FALLA'}] {nombre}: {valor:.8g} (esperado {esperado:.8g}, tol {tol:g})", flush=True)


print("1. Orbital 1s hidrogenoide (entropias exactas)")
g = Grid(rmax=70)
c = 2 * g.r * np.exp(-g.r) * np.sqrt(g.w)
revisa("S_r", Sr(g, c * c), 3 + np.log(np.pi), 1e-6)
revisa("S_p", Sp(ft(g, c, 0, PG) ** 2)[0], np.log(32 * np.pi ** 2) - 10 / 3, 1e-5)
print("2. Litio libre")
o = props(g, scf(g, 0))
revisa("E(1s^2 2s)", o["E"], -7.432727, 1e-6)
revisa("virial -V/T", -o["Vcoul"] / o["T"], 2, 1e-6)
print("3. Hellmann-Feynman contra diferencias finitas, V0 = 5, Rc = 2")
h = 1e-3
for l, n in ((0, "2s"), (1, "2p")):
    g = Grid(2., 5.)
    o = props(g, scf(g, l))
    d = (scf(Grid(2. + h, 5.), l)["E"] - scf(Grid(2. - h, 5.), l)["E"]) / (2 * h)
    revisa(f"dE/dRc, 1s^2 {n}", d, -4 * np.pi * 4 * 5 * o["rhoRc"], 1e-4)
print("4. Contra la malla radial (datos/malla)")
for V0 in (5, 1):
    m = json.load(open(os.path.join(AQUI, "..", "..", "datos", "malla", f"barrido_V0_{V0}.json")))
    for l, n in ((0, "2s"), (1, "2p")):
        dif = max(abs(scf(Grid(R, float(V0)), l)["E"] - next(v["E"] for k, v in m[n].items() if float(k) == R))
                  for R in (.8, 1., 2., 4., 10.))
        revisa(f"V0 = {V0}, 1s^2 {n}: max |dE| en 5 radios", dif, 0, 1.5e-5)
print("Todas las pruebas pasaron." if not fallas else f"{fallas} pruebas fallaron.")
sys.exit(bool(fallas))
