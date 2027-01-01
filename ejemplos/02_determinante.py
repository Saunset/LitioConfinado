"""Lección 2. Cuenta los 36 productos de <Phi|H|Phi> para 1s^2 2s y encuentra la energía.

Cada término del determinante es una permutación con su signo. Un producto solo
sobrevive si coinciden el espín de los tres electrones y los orbitales de los
electrones sobre los que el operador no actúa.
"""
from fractions import Fraction
from itertools import permutations, product


def signo(p):
    return (-1) ** sum(p[i] > p[j] for i in range(3) for j in range(i + 1, 3))


def energia(columnas):
    """columnas = [(orbital, espín), ...]. Devuelve los coeficientes de cada integral."""
    terminos = [(signo(p), [columnas[k] for k in p]) for p in permutations(range(3))]
    suma = {}
    for (s, a), (t, b) in product(terminos, terminos):
        if any(a[i][1] != b[i][1] for i in range(3)):     # espines distintos: cero
            continue
        for i in range(3):                                # h(i)
            if all(a[j] == b[j] for j in range(3) if j != i):
                nombre = f"<{a[i][0]}|h|{b[i][0]}>"
                suma[nombre] = suma.get(nombre, 0) + Fraction(s * t, 6)
        for i, j in ((0, 1), (0, 2), (1, 2)):             # 1/r_ij
            k = 3 - i - j
            if a[k] == b[k]:
                directa = a[i] == b[i]
                par = "-".join(sorted((a[i][0], a[j][0])))
                nombre = ("directa  " if directa else "intercambio  ") + par
                suma[nombre] = suma.get(nombre, 0) + Fraction(s * t, 6)
    return {n: int(c) for n, c in suma.items() if c}


if __name__ == "__main__":
    E = energia([("1s", "alfa"), ("1s", "beta"), ("2s", "alfa")])
    for nombre, c in E.items():
        print(f"{c:+d}  {nombre}")
    assert E == {"<1s|h|1s>": 2, "<2s|h|2s>": 1, "directa  1s-1s": 1,
                 "directa  1s-2s": 2, "intercambio  1s-2s": -1}
