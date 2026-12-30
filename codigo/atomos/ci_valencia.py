"""Interaccion de configuraciones completa (FCI) de los electrones de valencia, con 1s^2 congelado.

El espacio de orbitales tiene los 2s y 2p de Hartree-Fock de cada estado y funciones STO separadas (dentro
y fuera de Rc) con l = 0..lmax, ortogonales al 1s. Las integrales de dos electrones se escriben con armonicos reales,
    (ab|cd) = sum_k R^k(ab,cd) sum_q A^k_q(ab) A^k_q(cd),
y la FCI es la de PySCF con simetria D2h. Con 1s congelado la energia sigue siendo una cota superior.

Necesita pyscf (pip install pyscf).
"""
import itertools
import math
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.special import lpmv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_general import ATOMS, FEDVR, energy_expression, parse_config, scf

# irreps D2h de PySCF: Ag 0, B1g 1, B2g 2, B3g 3, Au 4, B1u 5, B2u 6, B3u 7.  B1:xy/z, B2:xz/y, B3:yz/x


def _slm(l, m, ct, ph):
    """Armonico esferico real."""
    am = abs(m)
    N = math.sqrt((2 * l + 1) / (4 * math.pi) * math.factorial(l - am) / math.factorial(l + am))
    P = N * lpmv(am, l, ct) * (-1) ** am
    return P if m == 0 else math.sqrt(2) * P * (np.cos(am * ph) if m > 0 else np.sin(am * ph))


def irrep(l, m):
    """Irrep D2h de S_lm segun su paridad en x, y, z."""
    am = abs(m)
    pz = (l - am) % 2
    py = 0 if m >= 0 else 1
    px = (am + py) % 2
    return {(0, 0, 0): 0, (1, 1, 0): 1, (1, 0, 1): 2, (0, 1, 1): 3,
            (1, 1, 1): 4, (0, 0, 1): 5, (0, 1, 0): 6, (1, 0, 0): 7}[(px, py, pz)]


def gaunt_real(lmax):
    """A[k][lm, l'm', q] = sqrt(4pi/(2k+1)) int S_lm S_kq S_l'm'."""
    x, w = np.polynomial.legendre.leggauss(2 * lmax + 4)
    nph = 8 * lmax + 8
    ph = 2 * np.pi * np.arange(nph) / nph
    X, PH = np.meshgrid(x, ph, indexing="ij")
    W = (w[:, None] * np.full(nph, 2 * np.pi / nph)).ravel()
    lm = [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]
    Y = np.array([_slm(l, m, X, PH).ravel() for l, m in lm])
    out = {}
    for k in range(2 * lmax + 1):
        Q = np.array([_slm(k, m, X, PH).ravel() for m in range(-k, k + 1)]) * math.sqrt(4 * np.pi / (2 * k + 1))
        A = np.einsum("ag,bg,qg,g->abq", Y, Y, Q, W, optimize=True)
        A[np.abs(A) < 1e-13] = 0
        out[k] = A
    return lm, out


def virtuales(g, Z, V0, Rc, l, n_in, n_out, n_glob=0, apretar=1.0):
    """Funciones de prueba para la correlacion, evaluadas en la malla (columnas = coeficientes DVR).

    Dentro son STO con exponentes en progresion geometrica y fuera decaen como exp(-eta r), unidas por
    continuidad en Rc. n_glob agrega STO en todo el espacio, para Rc chico, cuando la valencia esta afuera
    y se parece a la del atomo libre. Con pared impenetrable (V0=None) llevan el factor 1 - r/Rc."""
    r = g.r                                                   # apretar > 1: exponentes para correlacionar 1s
    lo, hi = {0: (0.6, 1.5 * Z), 1: (0.6, 1.0 * Z), 2: (1.0, 0.9 * Z), 3: (1.4, 0.9 * Z), 4: (1.8, 0.9 * Z)}[l]
    hi *= apretar
    P = lambda z, x: x ** (l + 1) * np.exp(-z * x)
    if Rc is None:
        F = [P(z, r) for z in np.geomspace(0.6 * lo, hi, n_in)]
    else:
        zs = np.geomspace(max(0.1, lo - 1.0 / Rc), hi, n_in)
        if V0 is None:
            F = [P(z, r) * (1 - r / Rc) for z in zs]
        else:
            k = math.sqrt(2 * (V0 + 0.4))
            eta = np.geomspace(0.8 * k, 2.2 * k, n_out)
            ext = [np.exp(-e * np.clip(r - Rc, 0, None)) for e in eta]
            F = [np.where(r <= Rc, P(z, r), P(z, Rc) * ext[0]) for z in zs]
            # parejas de decaimiento distinto, que se anulan en Rc
            F += [np.where(r <= Rc, 0.0, x - ext[0]) for x in ext[1:]]
            if n_glob:
                F += [P(z, r) for z in np.geomspace(0.6 * lo, 5 * lo, n_glob)]
    F = np.array(F).T * g.sw[:, None]
    return F / np.linalg.norm(F, axis=0)


class Valencia:
    """Integrales de valencia de un atomo en la malla FE-DVR, con el 1s de la configuracion cfg congelado.

    El espacio de orbitales contiene los 2s y 2p exactos (en la malla) de Hartree-Fock y las funciones de
    virtuales()."""

    def __init__(s, atomo, Rc, V0, cfg, term, n_in=(7, 7, 4), n_out=(3, 3, 2), n_glob=(0, 0, 0, 0, 0), core=True, apretar=1.0):
        """core=False correlaciona tambien los electrones 1s (el espacio incluye el 1s y no hay campo congelado)."""
        s.core = core
        Z = ATOMS[atomo]
        s.lmax = len(n_in) - 1
        s.g = g = FEDVR(Z, rmax=Rc, n=12, kmax=2 * s.lmax) if V0 is None else FEDVR(Z, Rc, V0, n=12, kmax=2 * s.lmax)
        sh = s.shells = parse_config(cfg)
        s.hf = scf(g, sh, energy_expression(sh, term))
        c1 = s.c1 = s.hf["C"][0]
        s.Ecore = 2 * c1 @ g.h(0) @ c1 + c1 @ g.J(c1, 0, 0, 0) @ c1 if core else 0.0
        X = {}
        for l in range(s.lmax + 1):
            fijos = ([c1] if l == 0 else []) + [c for (n, lj, _), c in zip(sh[1:], s.hf["C"][1:]) if lj == l]
            O = np.array(fijos).T if fijos else np.zeros((g.N, 0))
            F = virtuales(g, Z, V0, Rc, l, n_in[l], n_out[l], n_glob[l], apretar)
            for _ in range(2):
                F = F - O @ (O.T @ F)
            nr = np.linalg.norm(F, axis=0); F = F[:, nr > 1e-5] / nr[nr > 1e-5]
            w, U = np.linalg.eigh(F.T @ F)
            k = w > 1e-6 * w.max()
            F = F @ U[:, k] / np.sqrt(w[k])
            for _ in range(2):                                 # limpia el error de redondeo
                F = F - O @ (O.T @ F)
                F = np.linalg.qr(F)[0]
            # Virtuales que diagonalizan h + repulsion media de N-1 electrones. La FCI no cambia con esta rotacion,
            # pero su diagonalizacion converge antes.
            act = list(zip(sh, s.hf["C"]))[1 if core else 0:]
            nv = sum(q for (_, _, q), _ in act)
            campo = s.hval(l) + (nv - 1) / nv * sum(q * g.J(c, lj, 0, l) for (_, lj, q), c in act)
            F = F @ np.linalg.eigh(F.T @ campo @ F)[1]
            # con core=True el 1s queda fuera del espacio de valencia
            X[l] = np.column_stack([O[:, 1:] if l == 0 and core else O, F])
            assert np.abs(X[l].T @ X[l] - np.eye(X[l].shape[1])).max() < 1e-9
        s.set_orbitals(X)

    def hval(s, l):
        """h + 2J_1s - K_1s."""
        g = s.g
        if not s.core:
            return g.h(l)
        return g.h(l) + 2 * g.J(s.c1, 0, 0, l) - g.K(s.c1, 0, l, l) / (2 * l + 1)

    def set_orbitals(s, X):
        g = s.g
        s.X = X
        lm, A = gaunt_real(s.lmax)
        s.lab = [(l, i, m) for l in X for i in range(X[l].shape[1]) for m in range(-l, l + 1)]
        n = len(s.lab); s.n = n
        s.h1 = np.zeros((n, n)); eri = np.zeros((n,) * 4)
        num = {t: a for a, t in enumerate(s.lab)}
        pos = {l: np.array([[num[l, i, m] for m in range(-l, l + 1)] for i in range(X[l].shape[1])]) for l in X}
        for l in X:
            h = X[l].T @ s.hval(l) @ X[l]
            for m in range(2 * l + 1):
                s.h1[np.ix_(pos[l][:, m], pos[l][:, m])] = h
        off = {l: l * l for l in range(s.lmax + 1)}
        par = {(a, b): np.einsum("gi,gj->gij", X[a], X[b]).reshape(g.N, -1) for a in X for b in X}
        for la, lb, lc, ld in itertools.product(X, repeat=4):
            B = 0
            for k in range(max(abs(la - lb), abs(lc - ld)), min(la + lb, lc + ld) + 1):
                if (la + lb + k) % 2 or (lc + ld + k) % 2:
                    continue
                R = (par[la, lb].T @ (g.G[k] @ par[lc, ld])).reshape([X[q].shape[1] for q in (la, lb, lc, ld)])
                a1 = A[k][off[la]:off[la] + 2 * la + 1, off[lb]:off[lb] + 2 * lb + 1]
                a2 = A[k][off[lc]:off[lc] + 2 * lc + 1, off[ld]:off[ld] + 2 * ld + 1]
                B = B + np.einsum("ijkl,mnpq->imjnkplq", R, np.einsum("mno,pqo->mnpq", a1, a2), optimize=True)
            if not np.isscalar(B):
                ix = [pos[x].ravel() for x in (la, lb, lc, ld)]
                eri[np.ix_(*ix)] = B.reshape([len(x) for x in ix])
        s.eri = eri
        s.orbsym = np.array([irrep(l, m) for l, _, m in s.lab])

    def fci(s, nel, wfnsym, tol=1e-8, rdm=False, verbose=0):
        from pyscf import ao2mo, fci
        eri = ao2mo.restore(8, s.eri, s.n)
        cis = fci.direct_spin1_symm.FCI()
        cis.conv_tol, cis.max_cycle, cis.verbose, cis.max_space, cis.max_memory = tol, 120, verbose, 14, 6000
        e, c = cis.kernel(s.h1, eri, s.n, nel, orbsym=s.orbsym, wfnsym=wfnsym)
        s.vec = c
        s.ss = fci.spin_op.spin_square0(c, s.n, nel)[0] if s.n < 60 and nel[1] else None
        if rdm:
            s.dm = cis.make_rdm1(c, s.n, nel)
        return e + s.Ecore, bool(cis.converged)

    def naturales(s, nkeep):
        """Orbitales naturales radiales (matriz de densidad promediada en m), los nkeep[l] mas ocupados."""
        X, occ = {}, {}
        for l in s.X:
            m = s.X[l].shape[1]
            ix = np.array([[a for a, t in enumerate(s.lab) if t[0] == l and t[2] == q] for q in range(-l, l + 1)])
            D = sum(s.dm[np.ix_(i, i)] for i in ix)
            w, v = np.linalg.eigh(D)
            o = np.argsort(-w)[:nkeep[l]]
            X[l], occ[l] = s.X[l] @ v[:, o], w[o]
        return X, occ


# estado: (atomo, configuracion HF que da el 1s, termino, (n_alfa, n_beta) de valencia, irrep)
ESTADOS = {
    "Li 2Se": ("Li", "1s2 2s1", "2S"), "Li 2Po": ("Li", "1s2 2p1", "2P"),
    "Be 1S": ("Be", "1s2 2s2", "1S", (1, 1), 0), "Be 3Po": ("Be", "1s2 2s1 2p1", "3P", (2, 0), 5), "Be 3Pe": ("Be", "1s2 2p2", "3P", (2, 0), 1),
    "B 2Po": ("B", "1s2 2s2 2p1", "2P", (2, 1), 5), "B 4Pe": ("B", "1s2 2s1 2p2", "4P", (3, 0), 1), "B 4So": ("B", "1s2 2p3", "4S", (3, 0), 4),
    "C 3Pe": ("C", "1s2 2s2 2p2", "3P", (3, 1), 1), "C 5So": ("C", "1s2 2s1 2p3", "5S", (4, 0), 4),
    "N 4So": ("N", "1s2 2s2 2p3", "4S", (4, 1), 4), "N 4Pe": ("N", "1s2 2s1 2p4", "4P", (4, 1), 1),
}


# Bases. GRANDE y CHICO son para la valencia (CHICO si Rc < 1, cuando la valencia queda afuera). Las de nucleo
# son mas compactas y tienen exponentes mas grandes; con ellas solo se calcula la correccion de abrir el 1s.
GRANDE = dict(n_in=(5, 5, 3), n_out=(2, 2, 2))
CHICO = dict(n_in=(3, 3, 2), n_out=(1, 1, 1), n_glob=(4, 4, 3))
CHICO_N = dict(n_in=(3, 3, 1), n_out=(1, 1, 1), n_glob=(2, 2, 2))
NUCLEO = dict(n_in=(4, 3, 2), n_out=(1, 1, 1), apretar=1.3)
NUCLEO_CHICO = dict(n_in=(3, 2, 1), n_out=(1, 1, 1), n_glob=(2, 2, 1), apretar=1.3)
# electrones (alfa, beta) e irrep con todos los electrones
TODOS = {"Li 2Se": ((2, 1), 0), "Li 2Po": ((2, 1), 5), "Be 1S": ((2, 2), 0), "Be 3Po": ((3, 1), 5), "Be 3Pe": ((3, 1), 1),
         "B 2Po": ((3, 2), 5), "B 4Pe": ((4, 1), 1), "B 4So": ((4, 1), 4), "C 3Pe": ((4, 2), 1), "C 5So": ((5, 1), 4),
         "N 4So": ((5, 2), 4), "N 4Pe": ((5, 2), 1)}


def energia(estado, Rc, V0, detalle=False, **bas):
    """Energia de valencia, con 1s congelado."""
    c = ESTADOS[estado]
    if not bas:
        bas = GRANDE if Rc is None or V0 is None or Rc >= 1 else (CHICO_N if c[0] == "N" else CHICO)
    v = Valencia(c[0], Rc, V0, c[1], c[2], **bas)
    e, ok = v.fci(c[3], c[4])
    # el determinante de HF esta en el espacio: la FCI no puede quedar arriba
    assert e < v.hf["E"] + 1e-6, (estado, Rc, V0, e, v.hf["E"])
    if not ok:
        print("no converge", estado, Rc, V0, flush=True)
    return (e, v) if detalle else e


def energia_todo(estado, Rc, V0, **bas):
    """FCI con todos los electrones."""
    c = ESTADOS[estado]
    v = Valencia(c[0], Rc, V0, c[1], c[2], core=False, **bas)
    e, ok = v.fci(*TODOS[estado], tol=1e-7)
    assert e < v.hf["E"] + 1e-6, (estado, Rc, V0, e, v.hf["E"])
    if not ok:
        print("no converge (todo)", estado, Rc, V0, flush=True)
    return e


def energia_total(estado, Rc, V0, partes=False):
    """Valencia en la base grande + [todos los electrones - 1s congelado] en la base compacta."""
    grande = Rc is None or V0 is None or Rc >= 1
    if estado.startswith("Li"):
        e = energia_todo(estado, Rc, V0, **(dict(n_in=(6, 5, 3), n_out=(2, 2, 1), apretar=1.3) if grande else
                                            dict(n_in=(4, 3, 2), n_out=(1, 1, 1), n_glob=(4, 4, 1), apretar=1.3)))
        return (e, 0.0) if partes else e
    b = NUCLEO if grande else NUCLEO_CHICO
    ev = energia(estado, Rc, V0)
    dn = energia_todo(estado, Rc, V0, **b) - energia(estado, Rc, V0, **b)
    return (ev, dn) if partes else ev + dn


# cambios que se buscan: (estado de adentro, estado de afuera, V0, intervalo de la raiz de valencia)
CAMBIOS = [("Li 2Se", "Li 2Po", 1.0, (1.3, 1.8)), ("Li 2Po", "Li 2Se", 1.0, (1.8, 2.4)), ("Li 2Se", "Li 2Po", 5.0, (0.70, 0.80)),
           ("Li 2Po", "Li 2Se", 5.0, (2.5, 3.0)), ("Li 2Po", "Li 2Se", None, (2.8, 3.4)),
           ("Be 1S", "Be 3Po", 5.0, (0.62, 0.70)), ("Be 3Po", "Be 3Pe", 5.0, (0.66, 0.74)), ("Be 3Pe", "Be 1S", 5.0, (1.70, 1.95)),
           ("Be 3Pe", "Be 3Po", 5.0, (1.70, 1.95)), ("Be 3Pe", "Be 1S", None, (2.0, 2.4)), ("Be 3Pe", "Be 3Po", None, (2.0, 2.4)),
           ("B 4Pe", "B 4So", 5.0, (0.62, 0.72)), ("B 4So", "B 4Pe", 5.0, (1.2, 1.45)),
           ("B 4Pe", "B 2Po", 5.0, (1.6, 1.95)), ("B 4So", "B 4Pe", None, (1.5, 1.9)), ("B 4Pe", "B 2Po", None, (1.9, 2.3))]  # el articulo usa radios_ci.py para Be, B y C


def busca(a):
    """Raiz de E(A) - E(B): primero solo valencia; luego con la correccion del nucleo, que varia despacio con Rc
    y se interpola entre dos radios."""
    from scipy.optimize import brentq
    A, B, V0, (lo, hi) = a
    memo = {}
    li = A.startswith("Li")

    def f(x):
        if x not in memo:
            memo[x] = (energia_total if li else energia)(A, x, V0) - (energia_total if li else energia)(B, x, V0)
        return memo[x]

    def nuc(x):
        b = NUCLEO if V0 is None or x >= 1 else NUCLEO_CHICO
        return sum(sg * (energia_todo(q, x, V0, **b) - energia(q, x, V0, **b)) for sg, q in ((1, A), (-1, B)))
    d = dict(atomo=A.split()[0], V0="inf" if V0 is None else V0, adentro=A, afuera=B, R_valencia="", nucleo_mHa="", R_cruce="")
    if f(lo) * f(hi) > 0:
        return d
    x0 = brentq(f, lo, hi, xtol=5e-4)
    d["R_valencia"] = x0
    if li:
        d["R_cruce"] = x0
    else:
        n0 = nuc(x0)
        p = (f(x0 + 0.02) - f(x0 - 0.02)) / 0.04
        x1 = x0 - n0 / p
        n1 = nuc(x1)
        d["nucleo_mHa"] = n1 * 1e3
        g = lambda x: f(x) + n0 + (n1 - n0) * (x - x0) / (x1 - x0)
        u, v = sorted((x0, x1)); w = 0.6 * (v - u) + 1e-3
        d["R_cruce"] = brentq(g, u - w, v + w, xtol=5e-4)
    return d


if __name__ == "__main__":
    import csv
    from multiprocessing import Pool
    # python ci_valencia.py SALIDA.csv [procesos] [atomos]
    sel = [c for c in CAMBIOS if len(sys.argv) < 4 or c[0].split()[0] in sys.argv[3].split(",")]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p, open(sys.argv[1], "w", newline="") as f:
        w = None
        for d in p.imap_unordered(busca, sel, chunksize=1):
            if w is None:
                w = csv.DictWriter(f, fieldnames=d); w.writeheader()
            w.writerow(d); f.flush(); print(d, flush=True)
