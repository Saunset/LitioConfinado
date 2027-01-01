"""Lección 9. Lee los resultados guardados y encuentra dónde se cruzan 1s^2 2s y 1s^2 2p."""
import csv
from pathlib import Path

DATOS = Path(__file__).resolve().parent.parent / "datos"


def lee(archivo):
    with open(DATOS / archivo) as f:
        return [(float(x["Rc"]), float(x["E_2s"]), float(x["E_2p"])) for x in csv.DictReader(f)]


def cruces(filas):
    """Radios donde E(1s^2 2p) - E(1s^2 2s) cambia de signo, por interpolación lineal."""
    filas = sorted(filas)
    salida = []
    for (r1, s1, p1), (r2, s2, p2) in zip(filas, filas[1:]):
        d1, d2 = p1 - s1, p2 - s2
        if d1 * d2 < 0:
            salida.append(r1 - d1 * (r2 - r1) / (d2 - d1))
    return salida


if __name__ == "__main__":
    for V0, ref in ((1, (1.533, 2.194)), (5, (0.749, 2.788))):
        sin_base = lee(f"elementos_finitos/ef_V0_{V0}.csv")
        c = cruces(sin_base)
        print(f"V0 = {V0}: 1s^2 2p tiene menor energía para {c[0]:.3f} < Rc < {c[1]:.3f}")
        assert all(abs(a - b) < 2e-3 for a, b in zip(c, ref))
        exacta = {r: (s, p) for r, s, p in sin_base}
        errores = [(1000 * (s - exacta[r][0]), 1000 * (p - exacta[r][1]), r)
                   for r, s, p in lee(f"litio_V0_{V0}.csv") if r in exacta]
        es, ep = max(errores), max(errores, key=lambda e: e[1])
        print(f"   mayor error de la base: 1s^2 2s {es[0]:.0f} mHa (Rc = {es[2]:g}), "
              f"1s^2 2p {ep[1]:.0f} mHa (Rc = {ep[2]:g})")
