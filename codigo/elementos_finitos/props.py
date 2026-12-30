from gridhf import *
from scipy.special import spherical_jn
BBM = 3 * (1 + np.log(np.pi))
_x, _w, _ = gll(14)
def leg_moments(n):
    """matrix M: nodal values -> Legendre coefficients on one element (n GLL nodes)"""
    x, w, _ = gll(n); V = np.array([eval_legendre(k, x) for k in range(n)]).T
    return np.linalg.inv(V)
def nodal(g, c):
    P = np.r_[0, c / np.sqrt(g.w), 0]; r = np.r_[0, g.r, g.rmax]; return r, P
def osc(g, f, p):
    """int f(r) exp(i p r) dr exactly for the piecewise polynomial f (nodal values)"""
    n = g.n; M = leg_moments(n); out = np.zeros(len(p), complex)
    for e in range(len(g.b) - 1):
        a = M @ f[e * (n - 1):e * (n - 1) + n]
        h = (g.b[e + 1] - g.b[e]) / 2; m = (g.b[e + 1] + g.b[e]) / 2
        s = np.zeros(len(p), complex)
        for k in range(n): s += a[k] * 2 * (1j) ** k * spherical_jn(k, p * h)
        out += h * np.exp(1j * p * m) * s
    return out
def ft(g, c, l, p):
    r, P = nodal(g, c); q = np.sqrt(2 / np.pi)
    if l == 0: return q * osc(g, P, p).imag / p
    f = np.zeros_like(P); f[1:] = P[1:] / r[1:]
    a = q * (osc(g, f, p).imag / p ** 2 - osc(g, P, p).real / p)
    s = p < 0.5
    a[s] = q * np.array([np.sum(c * np.sqrt(g.w) * g.r * spherical_jn(1, k * g.r)) for k in p[s]])
    return a
PG = np.exp(np.linspace(np.log(1e-4), np.log(400), 3500)); LW = np.gradient(np.log(PG))
def xlnx(d): return np.where(d > 1e-300, d * np.log(np.maximum(d, 1e-300)), 0)
def Sr(g, dens):  # dens: 4 pi r^2 rho * w  (DVR weights, sums to 1)
    rho = dens / g.w / (4 * np.pi * g.r ** 2); return -np.sum(4 * np.pi * g.r ** 2 * g.w * xlnx(rho))
def Sp(F2):       # F2 = radial |F(p)|^2, int F2 p^2 dp = 1
    gam = F2 / (4 * np.pi); W = 4 * np.pi * PG ** 3 * LW; return -np.sum(W * xlnx(gam)), np.sum(W * gam)
def props(g, s):
    l = s['lo']; c1, c2 = s['c1'], s['c2']
    F1, F2 = ft(g, c1, 0, PG) ** 2, ft(g, c2, l, PG) ** 2
    o = dict(E=s['E'], e1=s['e1'], e2=s['e2'], conv=bool(s['conv']))
    for k, d, F in (('1s', c1 ** 2, F1), ('nl', c2 ** 2, F2), ('tot', (2 * c1 ** 2 + c2 ** 2) / 3, (2 * F1 + F2) / 3)):
        o['Sr_' + k] = Sr(g, d); o['Sp_' + k], o['np_' + k] = Sp(F)
    o['r1'] = c1 ** 2 @ g.r; o['r2'] = c2 ** 2 @ g.r
    # density at the wall and at the nucleus
    r, P1 = nodal(g, c1); _, P2 = nodal(g, c2)
    if g.Rc is not None:
        i = np.argmin(abs(r - g.Rc)); o['rhoRc'] = (2 * P1[i] ** 2 + P2[i] ** 2) / (4 * np.pi * g.Rc ** 2)
        o['pout2'] = np.sum(c2[g.r > g.Rc * (1 + 1e-9)] ** 2); o['pout1'] = np.sum(c1[g.r > g.Rc * (1 + 1e-9)] ** 2)
    from numpy.polynomial import polynomial as Pl
    M = leg_moments(g.n); h = (g.b[1] - g.b[0]) / 2
    def slope(P): # P'(0)
        a = M @ P[:g.n]; return sum(a[k] * (-1) ** (k - 1) * k * (k + 1) / 2 for k in range(1, g.n)) / h
    o['rho0'] = (2 * slope(P1) ** 2 + (slope(P2) ** 2 if l == 0 else 0)) / (4 * np.pi)
    J1, J2 = g.J(c1), g.J(c2)
    T = 2 * c1 @ (g.T @ c1) + c2 @ (g.T @ c2) + (l * (l + 1) / 2) * np.sum(c2 ** 2 / g.r ** 2)
    Vc = (2 * c1 ** 2 + c2 ** 2) @ g.Vw; o['T'] = T; o['Vwall'] = Vc; o['Vcoul'] = s['E'] - T - Vc
    return o
