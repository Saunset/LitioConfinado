"""Comparacion con Rodriguez-Bautista et al., JCP 143, 034103 (2015) e IJQC 118, e25571 (2018).

Su potencial no tiene -Z/r para r >= Rc y omite 1/r12 cuando algun electron esta afuera. Con esas dos
condiciones resolvemos el mismo problema en la malla. En cada radio se baja U0 poco a poco desde un valor
alto, usando los orbitales anteriores, para no caer en estados del continuo de la caja.

Uso: python comparar_rodriguez.py SALIDA.csv [procesos]
"""
import csv
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_general import ATOMS, FEDVR, energy_expression, parse_config, scf

BASE = {"He": ("1s2", None), "Li": ("1s2 2s1", None), "Be": ("1s2 2s2", None), "N": ("1s2 2s2 2p3", "4S"),
        "Ne": ("1s2 2s2 2p6", None)}
# (atomo, U0 que declara el articulo, U0 usado aqui, fuente): {Rc: (E, eps del ultimo orbital)}
PUB = {
    ("Li", 0.0, 0.0, "2018"): {2.5: (-7.2464, -.0105), 3: (-7.3007, -.0644), 4: (-7.3766, -.1403), 8: (-7.4312, -.1948)},
    ("Li", 0.5, 0.5, "2018"): {2.5: (-7.0172, .2177), 3: (-7.1727, .0632), 4: (-7.3252, -.0889), 8: (-7.4290, -.1927)},
    ("Be", 0.0, 0.0, "2018"): {1.5: (-13.6445, -.0105), 2.5: (-14.2996, -.2058), 5: (-14.5620, -.3010), 8: (-14.5728, -.3089)},
    ("Be", 0.5, 0.5, "2018"): {1.5: (-12.9055, .4055), 2.5: (-14.0977, -.0476), 5: (-14.5489, -.2858), 8: (-14.5724, -.3082)},
    ("Be", 0.0, 0.0, "2015"): {1.4: (-13.6016, -.0001), 1.54: (-13.6724, -.0180), 1.6: (-13.7200, -.0312), 2: (-14.0440, -.1269),
                               2.5: (-14.2994, -.2062), 3: (-14.4312, -.2494), 4: (-14.5336, -.2874)},
    ("Be", 1.0, 1.0, "2015"): {2.3: (-13.9613, .0117), 2.35: (-13.9990, -.0044), 2.4: (-14.0342, -.0197), 2.5: (-14.0978, -.0478),
                               3: (-14.3167, -.1506), 4: (-14.4935, -.2479)},
    ("Be", 1.0, 0.5, "2015"): {2.3: (-13.9613, .0117), 2.35: (-13.9990, -.0044), 2.4: (-14.0342, -.0197), 2.5: (-14.0978, -.0478),
                               3: (-14.3167, -.1506), 4: (-14.4935, -.2479)},
    ("N", 0.0, 0.0, "2018"): {.8: (-46.7843, -.0747), 1: (-49.7969, -.1958), 2: (-54.0308, -.5125), 8: (-54.4045, -.5709)},
    ("N", 0.5, 0.5, "2018"): {.8: (-45.2530, .3543), 1: (-48.7928, .1050), 2: (-53.8385, -.3898), 8: (-54.4045, -.5709)},
    ("He", 0.0, 0.0, "2018"): {.5: (-.6408, -.1974), .7: (-1.6253, -.4981), 1: (-2.3475, -.7219), 4: (-2.8615, -.9176)},
    ("He", 0.5, 0.5, "2018"): {.5: (.0308, .1903), .7: (-1.2065, -.2159), 1: (-2.1290, -.5466), 4: (-2.8611, -.9169)},
    ("He", 10.0, 10.0, "2015"): {.5: (4.2233, 2.7403), 1: (-1.1871, .1631), 1.5: (-2.3811, -.5432), 2: (-2.7116, -.7766), 3: (-2.8462, -.8969)},
    ("He", 10.0, 5.0, "2015"): {.5: (4.2233, 2.7403), 1: (-1.1871, .1631), 1.5: (-2.3811, -.5432), 2: (-2.7116, -.7766), 3: (-2.8462, -.8969)},
    ("Ne", 0.0, 0.0, "2018"): {.7: (-116.1346, -.3708), 1.5: (-127.8175, -.8019), 2.5: (-128.5098, -.8385), 5: (-128.5470, -.8503)},
    ("Ne", 0.5, 0.5, "2018"): {.7: (-114.6102, -.0085), 1.5: (-127.5328, -.6487), 2.5: (-128.4788, -.8080), 5: (-128.5469, -.8500)},
    ("Ne", 0.0, 0.0, "2015"): {1.6: (-128.0165, -.8108), 2: (-128.3919, -.8269), 2.5: (-128.5096, -.8386), 3: (-128.5374, -.8451), 4: (-128.5464, -.8496)},
}


def serie(k):
    s, Udecl, U, src = k
    cfg, t = BASE[s]; sh = parse_config(cfg); E = energy_expression(sh, t)
    want, out = PUB[k], []
    for Rc, (e, eps) in want.items():
        C = None
        for u in [x for x in (20, 14, 10, 7, 5, 3.5, 2.5, 1.7, 1.2, .8, .5, .3, .2, .1, .05) if x > U] + [U]:
            g = FEDVR(ATOMS[s], Rc, u, n=12, nuc_out=False, ee_out="alguno")
            r = scf(g, sh, E, guess=C)                # la malla no depende de U0
            C = r["C"]
        mine = max(r["eps"])
        out.append(dict(atomo=s, U0_articulo=Udecl, U0=U, fuente=src, Rc=Rc, E_pub=e, E=r["E"], dif_mHa=(e - r["E"]) * 1e3,
                        eps_pub=eps, eps=mine, conv=r["conv"], ligado=mine < U))
    return out


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p:
        rows = [r for x in p.imap(serie, PUB, chunksize=1) for r in x]
    with open(sys.argv[1], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['atomo']:3}{r['fuente']} U0={r['U0_articulo']:<4}->{r['U0']:<4} Rc={r['Rc']:<5} pub {r['E_pub']:10.4f} aqui {r['E']:10.4f} dif {r['dif_mHa']:8.2f}  eps {r['eps_pub']:8.4f} {r['eps']:8.4f} {'' if r['conv'] else 'NO CONV'}")
