"""UCCSD(T) de atomos confinados con las integrales radiales de Valencia, para N, O y F.

El 4S y el 4P del N, los 3P del O y los 2P y 2S del F tienen un solo determinante dominante: en ninguno se puede
pasar un par 2s^2 a 2p^2 y conservar el termino. Para ellos CCSD(T) sustituye a la FCI, que con 5 a 7 electrones
de valencia es muy grande, y permite correlacionar tambien 1s. En Be, B y C no sirve, porque mezclan 2s^2 con 2p^2.

    from cc_abierta import energia_cc
    energia_cc("N 4So", 0.85, 5.0, GRANDE, nucleo=True)      # todos los electrones
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")          # un hilo por proceso; antes de cargar numpy

import numpy as np
from pyscf import cc, gto, scf as pscf

from ci_valencia import Valencia

# determinante de cada estado: orbitales de valencia ocupados (0 = 2s; 1, 2, 3 = 2p) alfa y beta
DET = {
    "N 4So": ("N", "1s2 2s2 2p3", "4S", (0, 1, 2, 3), (0,)), "N 4Pe": ("N", "1s2 2s1 2p4", "4P", (0, 1, 2, 3), (1,)),
    "N 2Po": ("N", "1s2 2p5", "2P", (1, 2, 3), (1, 2)), "O 1Se": ("O", "1s2 2p6", "1S", (1, 2, 3), (1, 2, 3)),
    "O 3Pe": ("O", "1s2 2s2 2p4", "3P", (0, 1, 2, 3), (0, 1)), "O 3Po": ("O", "1s2 2s1 2p5", "3P", (0, 1, 2, 3), (1, 2)),
    "F 2Po": ("F", "1s2 2s2 2p5", "2P", (0, 1, 2, 3), (0, 1, 2)), "F 2Se": ("F", "1s2 2s1 2p6", "2S", (0, 1, 2, 3), (1, 2, 3)),
}


def energia_cc(estado, Rc, V0, bas, nucleo=False, detalle=False):
    """Energia total. nucleo=False congela 1s^2 como en ci_valencia."""
    atomo, cfg, term, oa, ob = DET[estado]
    v = Valencia(atomo, Rc, V0, cfg, term, core=not nucleo, **bas)
    k = int(nucleo)                                              # con nucleo=True el orbital s numero 0 es 1s
    val = [v.lab.index((0, k, 0))] + [v.lab.index((1, 0, m)) for m in (-1, 0, 1)]
    s1 = [v.lab.index((0, 0, 0))] if nucleo else []
    occ = np.zeros((2, v.n))
    for fila, o in zip(occ, (oa, ob)):
        fila[s1 + [val[i] for i in o]] = 1
    na, nb = occ.sum(1).astype(int)
    mol = gto.M(verbose=0); mol.nelectron = int(na + nb); mol.spin = int(na - nb); mol.incore_anyway = True
    mf = pscf.UHF(mol)
    mf.get_hcore = lambda *a: v.h1
    mf.get_ovlp = lambda *a: np.eye(v.n)
    from pyscf import ao2mo
    mf._eri = ao2mo.restore(8, v.eri, v.n)
    mf.energy_nuc = lambda *a: 0.0
    mf.max_cycle, mf.conv_tol = 200, 1e-10
    # la ocupacion se sigue por superposicion con el determinante de partida
    C0 = np.array([np.eye(v.n)] * 2)
    pscf.addons.mom_occ_(mf, C0, occ)
    mf.kernel(np.array([np.diag(o) for o in occ]))
    e_hf = mf.e_tot + v.Ecore
    # orbitales ocupados primero, como pide UCCSD
    ix = [np.argsort(-o, kind="stable") for o in mf.mo_occ]
    mf.mo_coeff = np.array([c[:, i] for c, i in zip(mf.mo_coeff, ix)])
    mf.mo_energy = np.array([e[i] for e, i in zip(mf.mo_energy, ix)])
    mf.mo_occ = np.array([o[i] for o, i in zip(mf.mo_occ, ix)])
    c = cc.UCCSD(mf); c.verbose, c.max_cycle, c.conv_tol = 0, 200, 1e-8
    c.kernel()
    t = c.ccsd_t()
    e = c.e_tot + t + v.Ecore
    if not (mf.converged and c.converged):
        print("no converge", estado, Rc, V0, mf.converged, c.converged, flush=True)
    if detalle:
        return e, dict(HF=v.hf["E"], UHF=e_hf, CCSD=c.e_tot + v.Ecore, T=t, n=v.n, S2=mf.spin_square()[0])
    return e
