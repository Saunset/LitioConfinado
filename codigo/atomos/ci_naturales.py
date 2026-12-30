"""FCI de valencia con orbitales naturales, para poder incluir l = 3 (y l = 4) sin que el espacio crezca demasiado.

1. Para cada l se prepara un conjunto grande de funciones (dentro, fuera y en todo el espacio).
2. Una FCI con s y p da los orbitales naturales s y p. Otra, con 2s, 2p y todas las d, da los naturales d, y
   lo mismo para f y g. Los orbitales de Hartree-Fock siempre se conservan.
3. La FCI final usa los n[l] orbitales mas ocupados de cada l.

    from ci_naturales import energia_nat
    energia_nat("C 3Pe", 1.56, 5.0, (5, 5, 3, 2))
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")          # un hilo por proceso; antes de cargar numpy

import math

import numpy as np

from ci_valencia import ESTADOS, Valencia, virtuales

# funciones de partida para cada l; con ellas ninguna FCI pasa de 63 orbitales, el limite de PySCF
N_IN, N_OUT, N_GLOB = (9, 7, 6, 4, 3), (2, 2, 2, 2, 1), (4, 4, 4, 3, 2)


class Naturales(Valencia):
    def __init__(s, estado, Rc, V0, n):
        """n = numero de orbitales radiales de cada l en la FCI final (sin contar 1s)."""
        atomo, cfg, term, s.nel, s.irr = ESTADOS[estado]
        # espacio minimo para tener la malla, el 1s y los orbitales de HF con lmax = len(n) - 1
        super().__init__(atomo, Rc, V0, cfg, term, n_in=(1,) * len(n), n_out=(1,) * len(n))
        s.n_final = n
        oc = {l: s.X[l][:, :k] for l, k in ((0, int("2s" in cfg)), (1, int("2p" in cfg)))}
        cand = {l: s.candidatos(l, oc.get(l), atomo, Rc, V0) for l in range(len(n))}
        V = {}
        # naturales s y p
        X = {l: np.column_stack([oc[l], cand[l]]) for l in (0, 1)}
        D = s.densidad(X)
        for l in (0, 1):
            V[l] = s.escoge(cand[l], D[l], oc[l].shape[1], n[l])
        base = {l: np.column_stack([oc[l], V[l][:, :1 - oc[l].shape[1]]]) for l in (0, 1)}      # un 2s y un 2p
        for l in range(2, len(n)):
            D = s.densidad({**base, l: cand[l]})
            V[l] = s.escoge(cand[l], D[l], 0, n[l])
        # los virtuales se dejan casi canonicos: la energia es la misma y la diagonalizacion converge antes
        for l in V:
            V[l] = V[l] @ np.linalg.eigh(V[l].T @ (s.hval(l) + s.campo_medio(l)) @ V[l])[1]
        s.set_orbitals({l: np.column_stack([oc[l], V[l]]) if l < 2 else V[l] for l in range(len(n))})

    def candidatos(s, l, O, atomo, Rc, V0):
        g = s.g
        F = virtuales(g, g.Z, V0, Rc, l, N_IN[l], N_OUT[l], 0 if V0 is None else N_GLOB[l])
        fijo = np.column_stack([a for a in ((s.c1,) if l == 0 else ()) + ((O,) if O is not None and O.shape[1] else ())]) \
            if l == 0 or (O is not None and O.shape[1]) else np.zeros((g.N, 0))
        F = F - fijo @ (fijo.T @ F)
        F = F / np.linalg.norm(F, axis=0)
        w, U = np.linalg.eigh(F.T @ F)
        k = w > 1e-7 * w.max()
        F = F @ U[:, k] / np.sqrt(w[k])
        for _ in range(2):
            F = np.linalg.qr(F - fijo @ (fijo.T @ F))[0]
        # casi canonicos: h + campo de los electrones de valencia
        campo = s.hval(l) + s.campo_medio(l)
        return F @ np.linalg.eigh(F.T @ campo @ F)[1]

    def campo_medio(s, l):
        sh = s.shells[1:]
        nv = sum(q for _, _, q in sh)
        return (nv - 1) / nv * sum(q * s.g.J(c, lj, 0, l) for (_, lj, q), c in zip(sh, s.hf["C"][1:]))

    def densidad(s, X):
        """Matriz de densidad radial (promedio sobre m) de la FCI en el espacio X."""
        s.set_orbitals(X)
        s.fci(s.nel, s.irr, tol=1e-6, rdm=True)
        D = {}
        for l in X:
            ix = [[a for a, t in enumerate(s.lab) if t[0] == l and t[2] == q] for q in range(-l, l + 1)]
            D[l] = sum(s.dm[np.ix_(i, i)] for i in ix)
        return D

    @staticmethod
    def escoge(F, D, no, n):
        """Los n - no naturales mas ocupados del bloque virtual, que no toca los no orbitales de HF."""
        w, U = np.linalg.eigh(D[no:, no:])
        return F @ U[:, np.argsort(-w)[:n - no]]


def energia_nat(estado, Rc, V0, n, detalle=False):
    v = Naturales(estado, Rc, V0, n)
    e, ok = v.fci(v.nel, v.irr)
    assert e < v.hf["E"] + 1e-6, (estado, Rc, V0, e, v.hf["E"])
    if not ok:
        print("no converge", estado, Rc, V0, n, flush=True)
    return (e, v) if detalle else e
