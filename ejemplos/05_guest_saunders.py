"""Lección 5. El ciclo autoconsistente de 1s^2 2s con dos funciones base (litio libre).

Con dos funciones solo hay un giro posible, el de 1s con 2s. El programa imprime la
energía y el elemento 1s-2s de la matriz de Guest y Saunders, que es la mitad de dE/dtheta.
"""
import numpy as np
from scipy.linalg import eigh

z = np.array([2.68, 0.34])
A, P = z[:, None] + z[None, :], np.outer(z, z)
S = 8 * P**1.5 / A**3                                     # traslape
H = 4 * P**2.5 / A**3 - 12 * P**1.5 / A**2                # cinética + núcleo
a, b = A[:, :, None, None], A[None, None, :, :]
R = 32 * (P[:, :, None, None] * P)**1.5 * (a**2 + 3*a*b + b**2) / (a**2 * b**2 * (a + b)**3)


def J(c):
    return np.einsum("mnls,l,s->mn", R, c, c)


def K(c):
    return np.einsum("mlns,l,s->mn", R, c, c)


def energia(c1, c2):
    return (2 * c1 @ H @ c1 + c2 @ H @ c2 + c1 @ J(c1) @ c1
            + 2 * c2 @ J(c1) @ c2 - c2 @ K(c1) @ c2)


def ciclo(vueltas=4):
    _, C = eigh(H, S)                                     # empieza sin repulsión
    historia = []
    for _ in range(vueltas):
        c1, c2 = C.T
        Fa = H + 2 * J(c1) + J(c2) - K(c1) - K(c2)        # lo que siente un electrón alfa
        Fb = H + 2 * J(c1) + J(c2) - K(c1)                # lo que siente el electrón beta
        M = C.T @ (Fa + Fb) @ C / 2
        M[0, 1] = M[1, 0] = c1 @ Fb @ c2                  # el giro 1s-2s solo mueve al beta
        historia.append((energia(c1, c2), M[0, 1]))
        _, C = eigh(S @ C @ M @ C.T @ S, S)
    return historia


if __name__ == "__main__":
    print("vuelta        E          R(1s,2s)")
    h = ciclo()
    for i, (E, r) in enumerate(h):
        print(f"{i:4d}   {E:12.8f}   {r:10.2e}")
    assert abs(h[-1][0] + 7.40184994) < 1e-7 and abs(h[-1][1]) < abs(h[0][1]) * 1e-2
