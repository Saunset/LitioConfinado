"""Basis-set-free Hartree-Fock for 1s^2 nl (nl = 2s, 2p) in a penetrable spherical cavity.

Finite-element / Gauss-Lobatto DVR on r with an element boundary exactly at Rc,
so the jump of P'' at the wall is represented without error. Atomic units.

Es el "programa independiente de elementos finitos" de la Seccion 4.7 de la tesis.
    g = Grid(Rc, V0);  s = scf(g, lo)      # lo = 0: 1s^2 2s;  lo = 1: 1s^2 2p
    s["E"], s["e1"], s["e2"], s["conv"]    # energia, energias orbitales, convergencia
"""
import numpy as np
from scipy.linalg import eigh
from scipy.special import eval_legendre, spherical_jn
from numpy.polynomial import legendre as L

Z = 3.0

def gll(n):
    c = np.zeros(n); c[-1] = 1
    x = np.concatenate([[-1.0], np.sort(L.legroots(L.legder(c)).real), [1.0]])
    w = 2.0 / (n * (n - 1) * eval_legendre(n - 1, x) ** 2)
    d = np.zeros((n, n)); p = eval_legendre(n - 1, x)
    for i in range(n):
        for j in range(n):
            if i != j: d[i, j] = p[i] / p[j] / (x[i] - x[j])
    d[0, 0] = -n * (n - 1) / 4; d[-1, -1] = n * (n - 1) / 4
    return x, w, d

def breakpoints(Rc, rmax):
    b = np.concatenate([[0, .1, .25, .5, .8, 1.2, 1.7, 2.4, 3.3, 4.5, 6, 8, 10.5, 13.5, 17, 21, 26, 32, 39, 47, 56, 66, 78, 90, 105, 120]])
    b = b[b < rmax - 1e-9]
    b = np.append(b, rmax)
    if Rc is None: return b
    # drop breakpoints that crowd the wall, then insert the wall itself plus a refined layer
    b = np.array([x for x in b if x == 0 or x == rmax or abs(x - Rc) > 0.12 * Rc])
    extra = [Rc]
    if Rc < 0.1: extra += [Rc / 2, 2 * Rc]
    return np.unique(np.concatenate([b, extra]))

class Grid:
    def __init__(s, Rc=None, V0=0.0, rmax=60.0, n=14):
        s.Rc, s.V0, s.rmax = Rc, V0, rmax
        x, w, d = gll(n)
        b = breakpoints(Rc, rmax); ne = len(b) - 1
        N = ne * (n - 1) + 1
        r = np.zeros(N); W = np.zeros(N); K = np.zeros((N, N)); fuera = np.zeros(N)
        for e in range(ne):
            h = (b[e + 1] - b[e]) / 2; ix = np.arange(e * (n - 1), e * (n - 1) + n)
            r[ix] = b[e] + h * (x + 1); W[ix] += h * w
            K[np.ix_(ix, ix)] += d.T @ np.diag(w) @ d / h
            if Rc is not None and b[e] >= Rc - 1e-12: fuera[ix] += h * w
        fuera /= W   # parte del peso de cada nodo que queda en r > Rc (en la pared, solo la del elemento de fuera)
        i = slice(1, -1)
        s.b, s.n = b, n
        s.r, s.w = r[i], W[i]; sw = np.sqrt(s.w)
        s.T = 0.5 * K[i, i] / np.outer(sw, sw)
        s.fuera = fuera[i]; s.Vw = V0 * s.fuera
        s.G = []
        for k in (0, 1):
            inv = np.linalg.inv(2 * s.T + np.diag(k * (k + 1) / s.r ** 2))
            s.G.append((2 * k + 1) * inv / np.outer(s.r * sw, s.r * sw) * np.outer(sw, sw) / np.outer(sw, sw)
                       + np.outer(s.r ** k, s.r ** k) / rmax ** (2 * k + 1))
        s.H = [s.T + np.diag(l * (l + 1) / (2 * s.r ** 2) - Z / s.r + s.Vw) for l in (0, 1)]
    def J(s, c, k=0): return s.G[k] @ (c * c)
    def X(s, c, k): return np.outer(c, c) * s.G[k]
    def interp_from(s, g, c):
        """map coefficient vector of another grid onto this one"""
        P = np.interp(s.r, np.r_[0, g.r, g.rmax], np.r_[0, c / np.sqrt(g.w), 0])
        c = P * np.sqrt(s.w); return c / np.linalg.norm(c)

def energy(g, c1, c2, lo):
    kx = lo; wx = 1.0 if lo == 0 else 1 / 3
    J1 = g.J(c1); J2 = g.J(c2)
    ex = c1 * c2
    I1 = c1 @ g.H[0] @ c1; I2 = c2 @ g.H[lo] @ c2
    F11 = (c1 * c1) @ J1; F12 = (c2 * c2) @ J1; Gx = ex @ g.G[kx] @ ex
    return 2 * I1 + I2 + F11 + 2 * F12 - wx * Gx

def scf(g, lo, guess=None, tol=1e-11, maxit=400, core_only=False):
    N = len(g.r)
    if guess is None:
        _, v = eigh(g.H[0], subset_by_index=[0, 1]); c1 = v[:, 0]
        # core first
        for _ in range(60):
            e, v = eigh(g.H[0] + np.diag(g.J(c1)), subset_by_index=[0, 1])
            c1n = v[:, 0] * np.sign(v[:, 0].sum()); 
            c = c1 * np.sign(c1.sum()) * .4 + .6 * c1n; c1 = c / np.linalg.norm(c)
        if core_only:
            for _ in range(200):
                _, v = eigh(g.H[0] + np.diag(g.J(c1)), subset_by_index=[0, 0]); c1n = v[:, 0] * np.sign(v[:, 0].sum())
                d = np.linalg.norm(c1n - c1); c1 = c1n if d < 1e-3 else (c1 + c1n) / np.linalg.norm(c1 + c1n)
                if d < 1e-11: break
            E = 2 * c1 @ g.H[0] @ c1 + (c1 * c1) @ g.J(c1)
            return dict(E=E, c1=c1)
        F2 = g.H[lo] + 2 * np.diag(g.J(c1)) - (1 if lo == 0 else 1 / 3) * g.X(c1, lo)
        if lo == 0:
            e, v = eigh(F2, subset_by_index=[0, 1]); c2 = v[:, 1]
            c2 = c2 - c1 * (c1 @ c2); c2 /= np.linalg.norm(c2)
        else:
            e, v = eigh(F2, subset_by_index=[0, 0]); c2 = v[:, 0]
    else: c1, c2 = guess
    Fs, Rs = [], []; Eold = 0; conv = False
    for it in range(maxit):
        J1, J2 = g.J(c1), g.J(c2)
        if lo == 0:
            K1, K2 = g.X(c1, 0), g.X(c2, 0)
            Fa = g.H[0] + np.diag(2 * J1 + J2) - K1 - K2
            Fb = Fa + K2
            Pc, Po = np.outer(c1, c1), np.outer(c2, c2); Q = np.eye(N) - Pc - Po
            # Guest-Saunders ROHF: closed-open Fb, open-virtual Fa, rest average
            A = .5 * (Fa + Fb); D = Fb - Fa
            R = A + .5 * (Pc @ D @ Po + Po @ D @ Pc) - .5 * (Po @ D @ Q + Q @ D @ Po)
            occ = Pc + .5 * Po
            err = R @ occ - occ @ R
            mats, errs = R[None], err[None]
        else:
            F1 = g.H[0] + np.diag(J1 + J2) - .5 / 3 * g.X(c2, 1)
            F2 = g.H[1] + 2 * np.diag(J1) - g.X(c1, 1) / 3
            P1, P2 = np.outer(c1, c1), np.outer(c2, c2)
            mats = np.array([F1, F2]); errs = np.array([F1 @ P1 - P1 @ F1, F2 @ P2 - P2 @ F2])
        E = energy(g, c1, c2, lo); rn = np.abs(errs).max()
        if rn < 1e-8 and abs(E - Eold) < tol: conv = True; break
        Eold = E
        Fs.append(mats); Rs.append(errs.ravel()); Fs, Rs = Fs[-8:], Rs[-8:]
        m = len(Fs)
        if m > 1:
            Bm = -np.ones((m + 1, m + 1)); Bm[-1, -1] = 0
            RR = np.array(Rs); Bm[:m, :m] = RR @ RR.T; sc = Bm[m - 1, m - 1]; Bm[:m, :m] /= sc
            y = np.zeros(m + 1); y[-1] = -1
            try: q = np.linalg.solve(Bm, y)[:m]
            except np.linalg.LinAlgError: q = np.r_[np.zeros(m - 1), 1.]
            mats = np.tensordot(q, np.array(Fs), 1)
        if lo == 0:
            _, v = eigh(mats[0], subset_by_index=[0, 1]); c1, c2 = v[:, 0], v[:, 1]
        else:
            _, v = eigh(mats[0], subset_by_index=[0, 0]); c1 = v[:, 0]
            _, v = eigh(mats[1], subset_by_index=[0, 0]); c2 = v[:, 0]
    c1 = c1 * np.sign(c1[0]); c2 = c2 * np.sign(c2[-len(c2) // 2])
    J1, J2 = g.J(c1), g.J(c2)
    kx = 1. if lo == 0 else 1 / 3
    e1 = c1 @ g.H[0] @ c1 + (c1 * c1) @ (J1 + J2) - .5 * kx * (c1 * c2) @ g.G[lo] @ (c1 * c2)
    e2 = c2 @ g.H[lo] @ c2 + 2 * (c2 * c2) @ J1 - kx * (c1 * c2) @ g.G[lo] @ (c1 * c2)
    return dict(E=E, c1=c1, c2=c2, e1=e1, e2=e2, it=it, conv=conv, lo=lo, res=rn)
