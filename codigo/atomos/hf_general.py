"""
Hartree-Fock de configuracion (energia media o termino LS) para atomos de varios electrones
en un pozo esferico finito V(r) = V0 * Theta(r - Rc), con tres representaciones:

  * FE-DVR (elementos finitos con puntos de Gauss-Lobatto, frontera de elemento en Rc):
    limite de Hartree-Fock, sin error de base.
  * Base STO global (la de la tesis, o una base even-tempered mas grande).
  * Base STO separada (dividida): funciones interiores (r < Rc) y exteriores (r > Rc),
    unidas por continuidad de P(r) en la pared.

La energia se escribe siempre como una combinacion lineal de integrales radiales,

    E = sum_i a_i I_i + sum b^k_ij F^k(i,j) + sum g^k_ij G^k(i,j),

con coeficientes que salen de
  * la formula de Cowan para la energia media (energy_expression(..., term=None)), o
  * la regla de la suma diagonal de Slater sobre determinantes (term='3P', '4S', ...),
    que da la energia de un termino LS con orbitales radiales comunes.

El mismo SCF (operadores de Fock obtenidos al derivar E) sirve para las tres representaciones.
Unidades atomicas.
"""

import itertools
import math
from fractions import Fraction

import numpy as np
from numpy.polynomial import legendre as Leg
from scipy.linalg import eigh
from scipy.special import eval_legendre

L_OF = {"s": 0, "p": 1, "d": 2}
L_LET = "SPDFGHI"

# ---------------------------------------------------------------------------
# 1. Simbolos 3j y coeficientes c^k de Condon-Shortley
# ---------------------------------------------------------------------------
_f = math.factorial


def wigner3j(j1, j2, j3, m1, m2, m3):
    """Simbolo 3j para momentos angulares enteros (formula de Racah)."""
    if m1 + m2 + m3 != 0 or j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    tri = _f(j1 + j2 - j3) * _f(j1 - j2 + j3) * _f(-j1 + j2 + j3) / _f(j1 + j2 + j3 + 1)
    pre = math.sqrt(tri * _f(j1 + m1) * _f(j1 - m1) * _f(j2 + m2) * _f(j2 - m2) * _f(j3 + m3) * _f(j3 - m3))
    s = 0.0
    for t in range(0, j1 + j2 + j3 + 1):
        d = [t, j3 - j2 + t + m1, j3 - j1 + t - m2, j1 + j2 - j3 - t, j1 - t - m1, j2 - t + m2]
        if min(d) < 0:
            continue
        s += (-1) ** t / np.prod([_f(x) for x in d])
    return (-1) ** (j1 - j2 - m3) * pre * s


def ck(k, l1, m1, l2, m2):
    """c^k(l1 m1, l2 m2) = (-1)^m1 sqrt((2l1+1)(2l2+1)) (l1 k l2;000)(l1 k l2;-m1 m1-m2 m2)."""
    return ((-1) ** m1 * math.sqrt((2 * l1 + 1) * (2 * l2 + 1))
            * wigner3j(l1, k, l2, 0, 0, 0) * wigner3j(l1, k, l2, -m1, m1 - m2, m2))


def three_j_000(a, b, c):
    return wigner3j(a, b, c, 0, 0, 0)


# ---------------------------------------------------------------------------
# 2. Configuraciones y expresiones de energia
# ---------------------------------------------------------------------------
def parse_config(cfg):
    """'1s2 2s1 2p3' -> [(1,0,2), (2,0,1), (2,1,3)]"""
    out = []
    for tok in cfg.split():
        n, l = int(tok[0]), L_OF[tok[1]]
        w = int(tok[2:]) if len(tok) > 2 else 1
        assert 0 < w <= 2 * (2 * l + 1), tok
        out.append((n, l, w))
    return out


def _add(E, key, val):
    if abs(val) > 1e-14:
        E[key] = E.get(key, 0.0) + val


def eav_expression(shells):
    """Cowan ec. 6.38-6.39."""
    E = {}
    for i, (n, l, w) in enumerate(shells):
        _add(E, ("I", i), w)
        if w > 1:
            p = w * (w - 1) / 2
            _add(E, ("F", 0, i, i), p)
            for k in range(2, 2 * l + 1, 2):
                _add(E, ("F", k, i, i), -p * (2 * l + 1) / (4 * l + 1) * three_j_000(l, k, l) ** 2)
        for j in range(i + 1, len(shells)):
            lj, wj = shells[j][1], shells[j][2]
            _add(E, ("F", 0, i, j), w * wj)
            for k in range(abs(l - lj), l + lj + 1):
                _add(E, ("G", k, i, j), -0.5 * w * wj * three_j_000(l, k, lj) ** 2)
    return E


def determinants(shells):
    """Todos los determinantes de la configuracion: tuplas de espin-orbitales (i, m, s)."""
    per_shell = []
    for i, (n, l, w) in enumerate(shells):
        so = [(i, m, s) for m in range(-l, l + 1) for s in (+1, -1)]
        per_shell.append(list(itertools.combinations(so, w)))
    for combo in itertools.product(*per_shell):
        yield tuple(x for c in combo for x in c)


def det_expression(shells, det):
    """Reglas de Slater para <D|H|D> en terminos de I, F^k, G^k."""
    E = {}
    for (i, m, s) in det:
        _add(E, ("I", i), 1.0)
    for a, b in itertools.combinations(det, 2):
        i, ma, sa = a
        j, mb, sb = b
        li, lj = shells[i][1], shells[j][1]
        ii, jj = min(i, j), max(i, j)
        for k in range(0, 2 * min(li, lj) + 1, 2):
            _add(E, ("F", k, ii, jj), ck(k, li, ma, li, ma) * ck(k, lj, mb, lj, mb))
        if sa == sb:
            for k in range(abs(li - lj), li + lj + 1):
                c2 = ck(k, li, ma, lj, mb) ** 2
                if i == j:
                    _add(E, ("F", k, i, i), -c2)
                else:
                    _add(E, ("G", k, ii, jj), -c2)
    return E


def _ML_MS(shells, det):
    return sum(m for _, m, _ in det), sum(s for _, _, s in det)   # MS en unidades de 1/2


def term_expression(shells, term):
    """Energia de un termino '2S+1 L' por la regla de la suma diagonal (cada termino debe
    aparecer una sola vez en la configuracion)."""
    S2 = int(term[:-1]) - 1          # 2S
    L = L_LET.index(term[-1])
    D, Ncount = {}, {}
    for det in determinants(shells):
        ML, MS = _ML_MS(shells, det)
        e = det_expression(shells, det)
        acc = D.setdefault((ML, MS), {})
        for k, v in e.items():
            _add(acc, k, v)
        Ncount[(ML, MS)] = Ncount.get((ML, MS), 0) + 1

    def n(ML, MS):
        return Ncount.get((ML, MS), 0)
    mult = n(L, S2) - n(L + 1, S2) - n(L, S2 + 2) + n(L + 1, S2 + 2)
    if mult != 1:
        raise ValueError(f"el termino {term} aparece {mult} veces en la configuracion")
    E = {}
    for (ML, MS), sgn in (((L, S2), 1), ((L + 1, S2), -1), ((L, S2 + 2), -1), ((L + 1, S2 + 2), 1)):
        for k, v in D.get((ML, MS), {}).items():
            _add(E, k, sgn * v)
    return E


def config_terms(shells):
    """Terminos LS de la configuracion con su multiplicidad."""
    Ncount = {}
    for det in determinants(shells):
        key = _ML_MS(shells, det)
        Ncount[key] = Ncount.get(key, 0) + 1
    out = []
    for (L, S2) in sorted(Ncount):
        if L < 0 or S2 < 0:
            continue
        m = (Ncount.get((L, S2), 0) - Ncount.get((L + 1, S2), 0)
             - Ncount.get((L, S2 + 2), 0) + Ncount.get((L + 1, S2 + 2), 0))
        if m > 0:
            out.append((f"{S2 + 1}{L_LET[L]}", m))
    return out


def energy_expression(shells, term=None):
    return eav_expression(shells) if term is None else term_expression(shells, term)


def pretty_expression(E, shells):
    """Texto LaTeX de la expresion (coeficientes racionales)."""
    names = [f"{n}{'spdf'[l]}" for n, l, _ in shells]
    parts = []
    for key in sorted(E, key=lambda k: ({"I": 0, "F": 1, "G": 2}[k[0]], k[1:])):
        v = Fraction(E[key]).limit_denominator(2000)
        if key[0] == "I":
            sym = f"I_{{{names[key[1]]}}}"
        else:
            sym = f"{key[0]}^{{{key[1]}}}({names[key[2]]},{names[key[3]]})"
        if v == 1:
            c = "+"
        elif v == -1:
            c = "-"
        elif v.denominator == 1:
            c = f"{'+' if v > 0 else '-'}{abs(v.numerator)}"
        else:
            c = f"{'+' if v > 0 else '-'}\\tfrac{{{abs(v.numerator)}}}{{{v.denominator}}}"
        parts.append(f"{c}{sym}")
    s = " ".join(parts)
    return s[1:] if s.startswith("+") else s


# ---------------------------------------------------------------------------
# 3. FE-DVR con frontera en Rc
# ---------------------------------------------------------------------------
def gll(n):
    c = np.zeros(n); c[-1] = 1
    x = np.concatenate([[-1.0], np.sort(Leg.legroots(Leg.legder(c)).real), [1.0]])
    w = 2.0 / (n * (n - 1) * eval_legendre(n - 1, x) ** 2)
    d = np.zeros((n, n)); p = eval_legendre(n - 1, x)
    for i in range(n):
        for j in range(n):
            if i != j:
                d[i, j] = p[i] / p[j] / (x[i] - x[j])
    d[0, 0] = -n * (n - 1) / 4; d[-1, -1] = n * (n - 1) / 4
    return x, w, d


def breakpoints(Z, Rc, rmax):
    inner = np.array([0, .03, .08, .16, .28, .45, .7]) * 3.0 / Z
    outer = np.array([1.0, 1.4, 1.9, 2.5, 3.3, 4.3, 5.5, 7, 9, 11.5, 14.5, 18, 22, 27, 33, 40, 48, 57, 67, 80])
    b = np.concatenate([inner, outer[outer > inner[-1] * 1.3]])
    b = b[b < rmax - 1e-9]
    b = np.append(b, rmax)
    if Rc is None:
        return np.unique(b)
    b = np.array([x for x in b if x == 0 or x == rmax or abs(x - Rc) > 0.12 * Rc])
    extra = [Rc]
    if Rc < 0.3:
        extra += [Rc / 2]
    return np.unique(np.concatenate([b, extra]))


class FEDVR:
    """Operadores en la representacion DVR (base ortonormal, un mismo espacio para todo l)."""

    def __init__(s, Z, Rc=None, V0=0.0, rmax=None, n=16, kmax=2, nuc_out=True, ee_out="todo"):
        """nuc_out=False quita -Z/r para r > Rc (potencial constante afuera, como Rodriguez-Bautista
        et al.). ee_out: 'todo' (1/r12 completo), 'ambos' (se omite si los dos electrones estan
        afuera) o 'alguno' (se omite si alguno esta afuera)."""
        s.Z, s.Rc, s.V0, s.nuc_out = Z, Rc, V0, nuc_out
        if rmax is None:
            rmax = 60.0 if Rc is None else max(60.0, Rc + 45.0)
        s.rmax = rmax
        x, w, d = gll(n)
        b = breakpoints(Z, Rc, rmax); ne = len(b) - 1
        N = ne * (n - 1) + 1
        r = np.zeros(N); W = np.zeros(N); K = np.zeros((N, N)); Vw = np.zeros(N); Wout = np.zeros(N)
        s.elems = []
        for e in range(ne):
            h = (b[e + 1] - b[e]) / 2; ix = np.arange(e * (n - 1), e * (n - 1) + n)
            r[ix] = b[e] + h * (x + 1); W[ix] += h * w
            K[np.ix_(ix, ix)] += d.T @ np.diag(w) @ d / h
            out = Rc is not None and b[e] >= Rc - 1e-12
            if out:
                Vw[ix] += V0 * h * w; Wout[ix] += h * w
            s.elems.append((b[e], b[e + 1], ix, h * w, out))
        Vw /= W
        s.out_frac = Wout / W
        i = slice(1, -1)
        s.b, s.n, s.N = b, n, N - 2
        s.r, s.w = r[i], W[i]; sw = np.sqrt(s.w)
        s.sw = sw
        s.T = 0.5 * K[i, i] / np.outer(sw, sw)
        s.Vw = Vw[i]; s.out_frac = s.out_frac[i]
        s.G = []
        for k in range(kmax + 1):
            inv = np.linalg.inv(2 * s.T + np.diag(k * (k + 1) / s.r ** 2))
            s.G.append((2 * k + 1) * inv / np.outer(s.r * sw, s.r * sw)
                       + np.outer(s.r ** k, s.r ** k) / rmax ** (2 * k + 1))
        if ee_out != "todo":
            f = s.out_frac
            q = 1 - np.outer(f, f) if ee_out == "ambos" else np.outer(1 - f, 1 - f)
            s.G = [G * q for G in s.G]
        s._h = {}
        s.iRc = None if Rc is None else int(np.argmin(abs(s.r - Rc)))

    # interfaz comun -------------------------------------------------------
    def dim(s, l):
        return s.N

    def h(s, l):
        if l not in s._h:
            nuc = s.Z / s.r * (1.0 if s.nuc_out else 1 - s.out_frac)
            s._h[l] = s.T + np.diag(l * (l + 1) / (2 * s.r ** 2) - nuc + s.Vw)
        return s._h[l]

    def J(s, cj, lj, k, li):
        return np.diag(s.G[k] @ (cj * cj))

    def K(s, cj, lj, k, li):
        return s.G[k] * np.outer(cj, cj)

    def guess(s, l, count):
        _, v = eigh(s.h(l), subset_by_index=[0, count - 1])
        return v

    # observables ------------------------------------------------------------
    def P_out(s, c):
        return float(np.sum(c * c * s.out_frac))

    def P_wall2(s, c):
        return float(c[s.iRc] ** 2 / s.w[s.iRc]) if s.iRc is not None else 0.0

    def r_mean(s, c):
        return float(np.sum(c * c * s.r))


# ---------------------------------------------------------------------------
# 4. Bases STO (global, even-tempered o separada) con integrales por cuadratura FE-DVR
# ---------------------------------------------------------------------------
class STOFunction:
    """R(r) = N r^(n-1) e^(-zeta r) en la region 'all', 'in' (r <= Rc) u 'out' (r >= Rc).
    Trabajamos con P(r) = r R(r)."""

    def __init__(s, n, l, zeta, region="all"):
        s.n, s.l, s.zeta, s.region = n, l, zeta, region
        s.N = (2 * zeta) ** (n + 0.5) / math.sqrt(_f(2 * n))

    def P(s, r):
        return s.N * r ** s.n * np.exp(-s.zeta * r)

    def dP(s, r):
        return s.N * (s.n * r ** (s.n - 1) - s.zeta * r ** s.n) * np.exp(-s.zeta * r)

    def active(s, out):
        return s.region == "all" or (s.region == "out") == out


class BasisOps:
    """Base de funciones radiales por bloque de l, ortonormalizada (ortogonalizacion canonica),
    con la condicion de continuidad de P en Rc para las bases separadas. Integrales por
    cuadratura de Gauss-Lobatto en cada elemento (exacta a precision de maquina para estas
    funciones) y R^k con los operadores de Poisson de la FE-DVR."""

    def __init__(s, grid, funcs_by_l, smin=1e-9):
        s.g = grid
        s.Z, s.Rc, s.V0 = grid.Z, grid.Rc, grid.V0
        g = grid
        s.blocks = {}
        start = 0
        Xs = []
        s.hblk = {}
        for l, funcs in funcs_by_l.items():
            m = len(funcs)
            # valores y derivadas por elemento
            Sm = np.zeros((m, m)); Tm = np.zeros((m, m)); Vm = np.zeros((m, m))
            pair_w = []               # contribuciones a los nodos globales (para Poisson)
            for (a, bnd, ix, hw, out) in g.elems:
                h = (bnd - a) / 2
                rr = a + h * (gll_x(g.n) + 1)
                F = np.array([f.P(rr) if f.active(out) else np.zeros_like(rr) for f in funcs]).T
                dF = np.array([f.dP(rr) if f.active(out) else np.zeros_like(rr) for f in funcs]).T
                with np.errstate(divide="ignore", invalid="ignore"):
                    inv_r2 = np.where(rr > 0, 1 / rr ** 2, 0.0)
                    inv_r = np.where(rr > 0, 1 / rr, 0.0)
                Wd = hw
                Sm += F.T @ (Wd[:, None] * F)
                Tm += 0.5 * dF.T @ (Wd[:, None] * dF) + 0.5 * l * (l + 1) * F.T @ ((Wd * inv_r2)[:, None] * F)
                Vm += -s.Z * F.T @ ((Wd * inv_r)[:, None] * F)
                if out:
                    Vm += s.V0 * F.T @ (Wd[:, None] * F)
                pair_w.append((ix, Wd, F))
            nrm = 1.0 / np.sqrt(np.diag(Sm))           # norma en su region
            Sm, Tm, Vm = (nrm[:, None] * A_ * nrm for A_ in (Sm, Tm, Vm))
            pair_w = [(ix, Wd, F * nrm) for ix, Wd, F in pair_w]
            # restriccion de continuidad de P en Rc (bases separadas)
            fin = [i for i, f in enumerate(funcs) if f.region == "in"]
            fout = [i for i, f in enumerate(funcs) if f.region == "out"]
            if fin and (fout or s.Rc is None):        # sin funciones de afuera: pared impenetrable, P(rmax) = 0
                A = np.zeros((1, m))
                for i in fin:
                    A[0, i] = nrm[i] * funcs[i].P(np.array([s.Rc or g.rmax]))[0]
                for i in fout:
                    A[0, i] = -nrm[i] * funcs[i].P(np.array([s.Rc]))[0]
                _, _, Vt = np.linalg.svd(A)
                C0 = Vt[1:].T            # espacio nulo
            else:
                C0 = np.eye(m)
            # normalizacion previa (solo condicionamiento) y ortogonalizacion canonica
            C0 = C0 / np.sqrt(np.einsum("ai,ab,bi->i", C0, Sm, C0))
            S0 = C0.T @ Sm @ C0
            ev, U = np.linalg.eigh(S0)
            keep = ev > smin * ev.max()
            X = C0 @ U[:, keep] / np.sqrt(ev[keep])
            s.blocks[l] = np.arange(start, start + X.shape[1])
            start += X.shape[1]
            s.hblk[l] = X.T @ (Tm + Vm) @ X
            Xs.append((l, X, pair_w))
        s.size = start
        # construimos, para cada funcion ortonormal, su contribucion nodal por elemento
        s._elem_vals = []
        for l, X, pair_w in Xs:
            s._elem_vals.append((l, [(ix, Wd, F @ X) for (ix, Wd, F) in pair_w]))
        s.kmax = len(g.G) - 1
        s._build_eri()

    def _pair_nodal(s, la, lb):
        """rho_ab en los nodos interiores: sum_e (h w) phi_a phi_b (con limites laterales)."""
        A = dict((l, v) for l, v in s._elem_vals)[la]
        B = dict((l, v) for l, v in s._elem_vals)[lb]
        na, nb = A[0][2].shape[1], B[0][2].shape[1]
        out = np.zeros((s.g.N + 2, na, nb))
        for (ix, Wd, Fa), (_, _, Fb) in zip(A, B):
            out[ix] += Wd[:, None, None] * Fa[:, :, None] * Fb[:, None, :]
        return out[1:-1]

    def _build_eri(s):
        g = s.g
        ls = sorted(s.blocks)
        # tensores necesarios: (la la | lb lb) para J y (la lb | lb la) para K
        s.pair = {}
        for la in ls:
            for lb in ls:
                if la <= lb:
                    s.pair[(la, lb)] = s._pair_nodal(la, lb)
        s.ERI = {}
        for k in range(s.kmax + 1):
            for (la, lb) in s.pair:
                for (lc, ld) in s.pair:
                    if (la + lb + k) % 2 or (lc + ld + k) % 2:
                        continue
                    if k < abs(la - lb) or k > la + lb or k < abs(lc - ld) or k > lc + ld:
                        continue
                    pa = s.pair[(la, lb)].reshape(g.N, -1)
                    pc = s.pair[(lc, ld)].reshape(g.N, -1)
                    # rho en DVR: p_i = sum_e hw phi phi ;  R = p^T (G / (W W)) p
                    M = pa.T @ g.G[k] @ pc
                    s.ERI[(k, la, lb, lc, ld)] = M.reshape(s.pair[(la, lb)].shape[1:] + s.pair[(lc, ld)].shape[1:])

    def _eri(s, k, la, lb, lc, ld):
        """R^k[ab|cd] con a en la, b en lb, ... (usa simetrias para pares no almacenados)."""
        key = (k, la, lb, lc, ld)
        if key in s.ERI:
            return s.ERI[key]
        if (k, lb, la, lc, ld) in s.ERI:
            return s.ERI[(k, lb, la, lc, ld)].transpose(1, 0, 2, 3)
        if (k, la, lb, ld, lc) in s.ERI:
            return s.ERI[(k, la, lb, ld, lc)].transpose(0, 1, 3, 2)
        if (k, lb, la, ld, lc) in s.ERI:
            return s.ERI[(k, lb, la, ld, lc)].transpose(1, 0, 3, 2)
        raise KeyError(key)

    def dim(s, l):
        return len(s.blocks[l])

    def h(s, l):
        return s.hblk[l]

    def J(s, cj, lj, k, li):
        return np.einsum("abcd,c,d->ab", s._eri(k, li, li, lj, lj), cj, cj)

    def K(s, cj, lj, k, li):
        return np.einsum("acdb,c,d->ab", s._eri(k, li, lj, lj, li), cj, cj)

    def guess(s, l, count):
        _, v = eigh(s.h(l))
        return v[:, :count]


_GLLX = {}


def gll_x(n):
    if n not in _GLLX:
        _GLLX[n] = gll(n)[0]
    return _GLLX[n]


# ---------------------------------------------------------------------------
# 5. SCF general (representacion ortonormal en cada bloque)
# ---------------------------------------------------------------------------
def energy(ops, shells, E, C):
    tot = 0.0
    cache = {}
    for key, v in E.items():
        if key[0] == "I":
            i = key[1]; l = shells[i][1]
            tot += v * C[i] @ ops.h(l) @ C[i]
        else:
            _, k, i, j = key
            li, lj = shells[i][1], shells[j][1]
            if key[0] == "F":
                M = ops.J(C[j], lj, k, li)
            else:
                M = ops.K(C[j], lj, k, li)
            tot += v * C[i] @ M @ C[i]
    return tot


def fock_matrices(ops, shells, E, C):
    """M_i tal que dE/dc_i = 2 M_i c_i."""
    M = [np.zeros((ops.dim(l), ops.dim(l))) for (_, l, _) in shells]
    for key, v in E.items():
        if key[0] == "I":
            i = key[1]
            M[i] = M[i] + v * ops.h(shells[i][1])
            continue
        _, k, i, j = key
        li, lj = shells[i][1], shells[j][1]
        if key[0] == "F":
            if i == j:
                M[i] = M[i] + 2 * v * ops.J(C[i], li, k, li)
            else:
                M[i] = M[i] + v * ops.J(C[j], lj, k, li)
                M[j] = M[j] + v * ops.J(C[i], li, k, lj)
        else:
            M[i] = M[i] + v * ops.K(C[j], lj, k, li)
            M[j] = M[j] + v * ops.K(C[i], li, k, lj)
    return M


def _effective_fock(Fs, M, C, idx, occ):
    """Fock efectivo de un bloque de simetria y su residuo.

    Sobre cada orbital ocupado actua su propio F_i; entre dos ocupados se usa
    g_ij = <i|M_i - M_j|j>, que se anula cuando los multiplicadores de Lagrange son simetricos."""
    O = np.column_stack([C[i] for i in idx])
    Fbar = sum(Fs[i] for i in idx) / len(idx)
    Feff = Fbar.copy()
    err = np.zeros_like(Fbar)
    n = len(idx)
    for a, i in enumerate(idx):
        c = C[i]
        dv = (Fs[i] - Fbar) @ c
        dv_out = dv - O @ (O.T @ dv)                 # parte ocupado-virtual
        X = np.outer(dv_out, c)
        Feff += X + X.T
        Feff += (c @ dv) * np.outer(c, c)            # elemento diagonal
        fv = Fs[i] @ c
        fv = fv - O @ (O.T @ fv)
        Y = np.outer(fv, c) * math.sqrt(occ[i])
        err += Y - Y.T
        for b in range(a + 1, n):
            j = idx[b]
            g = c @ (M[i] - M[j]) @ C[j]
            r = g / max(abs(occ[i] - occ[j]), 1.0)
            d = r - c @ Fbar @ C[j]
            Z = np.outer(c, C[j])
            Feff += d * (Z + Z.T)
            err += g * (Z - Z.T)
    return Feff, err


def scf(ops, shells, E, guess=None, maxit=300, tol=1e-10, rtol=1e-7, verbose=False, ndiis=8,
        shift=0.0):
    """SCF con DIIS. Los orbitales se siguen por maxima superposicion (MOM) despues de las
    primeras vueltas; al inicio se ocupan los mas bajos de cada bloque."""
    occ = [E.get(("I", i), 0.0) for i in range(len(shells))]
    blocks = {}
    for i, (n, l, w) in enumerate(shells):
        blocks.setdefault(l, []).append(i)
    for l in blocks:
        blocks[l].sort(key=lambda i: shells[i][0])
    if guess is None:
        C = [None] * len(shells)
        for l, idx in blocks.items():
            V = ops.guess(l, max(shells[i][0] for i in idx) - l)
            for i in idx:
                C[i] = V[:, shells[i][0] - l - 1].copy()
    else:
        C = [c.copy() for c in guess]
    Eold, conv, res = np.inf, False, 1.0
    hF, hE = [], []
    for it in range(maxit):
        M = fock_matrices(ops, shells, E, C)
        Fs = [M[i] / occ[i] for i in range(len(shells))]
        Etot = sum(0.5 * (C[i] @ M[i] @ C[i]) for i in range(len(shells)))
        Etot += 0.5 * sum(v * C[k[1]] @ ops.h(shells[k[1]][1]) @ C[k[1]] for k, v in E.items() if k[0] == "I")
        eff, errs = {}, []
        for l, idx in blocks.items():
            eff[l], e = _effective_fock(Fs, M, C, idx, occ)
            errs.append(e.ravel())
        err = np.concatenate(errs)
        res = np.abs(err).max()
        if verbose:
            print(it, Etot, res)
        if abs(Etot - Eold) < tol and res < rtol:
            conv = True
            break
        Eold = Etot
        hF.append(eff); hE.append(err)
        hF, hE = hF[-ndiis:], hE[-ndiis:]
        m = len(hF)
        use = eff
        if m > 1:
            RR = np.array(hE)
            B = -np.ones((m + 1, m + 1)); B[-1, -1] = 0
            B[:m, :m] = RR @ RR.T
            B[:m, :m] /= max(B[m - 1, m - 1], 1e-300)
            y = np.zeros(m + 1); y[-1] = -1
            q = np.linalg.lstsq(B, y, rcond=1e-14)[0][:m]
            use = {l: sum(qi * f[l] for qi, f in zip(q, hF)) for l in eff}
        Cn = [None] * len(shells)
        for l, idx in blocks.items():
            F = use[l]
            if shift:
                O = np.column_stack([C[i] for i in idx])
                F = F + shift * (np.eye(len(F)) - O @ O.T)
            nv = min(len(F), max(shells[i][0] for i in idx) - l + 3)
            _, V = eigh(F, subset_by_index=[0, nv - 1])
            if it < 4 and guess is None:
                order = [shells[i][0] - l - 1 for i in idx]     # aufbau dentro del bloque
            else:
                order = []
                for i in idx:
                    ov = np.abs(V.T @ C[i])
                    ov[order] = -1
                    order.append(int(np.argmax(ov)))
            for i, mm in zip(idx, order):
                c = V[:, mm]
                Cn[i] = c * (1.0 if c @ C[i] >= 0 else -1.0)
        C = Cn
    M = fock_matrices(ops, shells, E, C)
    # Dos subcapas s llenas (1s2 2s2): la energia no cambia al rotarlas entre si. Se eligen los
    # orbitales canonicos, para que eps, <r> y los nodos esten bien definidos. El operador comun
    # es M_i + 2(J_i - K_i), que sobre i mismo coincide con M_i.
    full = [i for i, (n, l, w) in enumerate(shells) if l == 0 and abs(occ[i] - 2) < 1e-12]
    if len(full) > 1:
        A = [M[i] + 2 * (ops.J(C[i], 0, 0, 0) - ops.K(C[i], 0, 0, 0)) for i in full]
        if max(np.abs(x - A[0]).max() for x in A) < 1e-8 * np.abs(A[0]).max():
            O = np.column_stack([C[i] for i in full])
            _, U = np.linalg.eigh(O.T @ A[0] @ O)
            for i, c in zip(full, (O @ U).T):
                C[i] = c
            M = fock_matrices(ops, shells, E, C)
    Etot = energy(ops, shells, E, C)
    eps = [C[i] @ M[i] @ C[i] / occ[i] for i in range(len(shells))]
    return dict(E=Etot, C=C, eps=eps, conv=conv, it=it, res=res)


# ---------------------------------------------------------------------------
# 6. Utilidades
# ---------------------------------------------------------------------------
ATOMS = {"He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10}


def solve_dvr(Z, cfg, term=None, Rc=None, V0=0.0, n=16, guess=None, **kw):
    g = FEDVR(Z, Rc, V0, n=n)
    sh = parse_config(cfg)
    E = energy_expression(sh, term)
    res = scf(g, sh, E, guess=guess, **kw)
    res["grid"] = g
    res["shells"] = sh
    return res
