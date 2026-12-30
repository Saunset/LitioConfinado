"""Figuras de bases, terminos y mapa del estado base.

Uso: python figuras_articulo.py DIR_DATOS DIR_SALIDA
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {2: "#257de0", 1: "#f47230", 0: "#00b894"}          # color = numero de electrones 2s
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "STIXGeneral"], "mathtext.fontset": "cm",
                     "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.8})
ATOMOS = ["He", "Li", "Be", "B", "C", "N", "O", "F", "Ne"]
ORDEN = {"He": "1s2", "Li": "1s2 2s1", "Be": "1s2 2s2", "B": "1s2 2s2 2p1", "C": "1s2 2s2 2p2", "N": "1s2 2s2 2p3",
         "O": "1s2 2s2 2p4", "F": "1s2 2s2 2p5", "Ne": "1s2 2s2 2p6"}
NORMAL = {"Li": "2S", "Be": "1S", "B": "2P", "C": "3P", "N": "4S", "O": "3P", "F": "2P"}


def leer(p):
    return list(csv.DictReader(open(p)))


def n2s(cfg):
    return next((int(t[2:]) for t in cfg.split() if t.startswith("2s")), 0)


def lab(cfg, t):
    c = "".join(f"{x[:2]}^{x[2:]}" if x[2:] != "1" else x[:2] for x in cfg.split()[1:])
    return f"${c}\\ ^{t[0]}{t[1]}$"


def fig_bases(datos, out):
    R = leer(f"{datos}/bases_convergencia.csv")
    B = [("global5", "global, 5", "#9cc4f3", "o"), ("global10", "global, 10", "#5a9de8", "s"), ("global14", "global, 14", "#1b5fae", "D"),
         ("sep5+5", "separada, 5+5", "#f8a77c", "^"), ("sep8+4", "separada, 8+4", "#c9500f", "v")]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for a, V in zip(ax, (1.0, 5.0)):
        for k, (b, l, c, m) in enumerate(B):
            y = [max(float(r["error_mHa"]) for r in R if r["atomo"] == s and float(r["V0"]) == V and r["base"] == b) for s in ATOMOS]
            a.plot(np.arange(9) + (k - 2) * 0.09, np.clip(y, 1e-3, None), m, color=c, ms=5.5, mec="white", mew=0.6, label=l)
        a.axhline(1.6, color=INK2, lw=0.8, ls=(0, (4, 3)))
        a.set_yscale("log"); a.set_xticks(range(9), ATOMOS); a.set_title(f"$V_0={V:g}$ Ha", fontsize=10); a.grid(axis="x", visible=False)
    ax[1].text(-0.35, 1.9, "1 kcal/mol", fontsize=7.5, color=INK2)
    ax[0].set_ylabel(r"error máximo (mHa)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=8.5, handletextpad=0.1, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{out}/fig_bases.pdf"); plt.close(fig)


def fig_terminos(datos, out, V=5.0):
    D = {}
    for r in leer(f"{datos}/terminos.csv"):
        if r["Rc"] != "inf" and float(r["V0"]) == V and r["termino"] != "media":
            D.setdefault(r["atomo"], {}).setdefault((r["config"], r["termino"]), {})[float(r["Rc"])] = float(r["E"])
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.0))
    for a, s in zip(ax.flat, ("Be", "B", "C", "N")):
        ref = D[s][(ORDEN[s], NORMAL[s])]
        R = np.array([x for x in sorted(ref) if x <= 4])
        fin = []
        base = {min(D[s], key=lambda k: D[s][k][x]) for x in ref}       # estados que llegan a ser el base
        for (cfg, t), e in D[s].items():
            y = np.array([e[x] - ref[x] for x in R])
            a.plot(R, y, color=COL[n2s(cfg)], lw=2.0 if (cfg, t) in base else 0.8, alpha=1 if (cfg, t) in base else 0.8)
            fin.append((y[-1], lab(cfg, t)))
        a.axhline(0, color=INK, lw=0.6)
        lo = min(min(e[x] - ref[x] for x in R) for e in D[s].values()); hi = max(x[0] for x in fin)
        a.set_ylim(lo * 1.1 - 0.02, max(hi, max(max(e[x] - ref[x] for x in R) for e in D[s].values())) + 0.05 * (hi - lo)); a.set_xlim(0, 4)
        fin.sort(); sep = 0.066 * np.ptp(a.get_ylim()); ys = []
        for y, _ in fin:
            ys.append(max(y, ys[-1] + sep) if ys else y)
        for y0, (y, l) in zip(ys, fin):
            a.annotate(l, (4, y), xytext=(4.16, y0), fontsize=7.5, va="center", annotation_clip=False,
                       arrowprops=dict(arrowstyle="-", color=INK2, lw=0.4, shrinkA=0, shrinkB=0))
        a.set_title(s, fontsize=10, loc="left"); a.set_xlabel(r"$R_c$ ($a_0$)")
    for a in ax[:, 0]:
        a.set_ylabel(r"$\Delta E$ (Ha)")
    fig.legend([plt.Line2D([], [], color=COL[k]) for k in (2, 1, 0)], [r"$2s^2$", r"$2s^1$", r"$2s^0$"], loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 0.97, 1), w_pad=2.5); fig.savefig(f"{out}/fig_terminos.pdf"); plt.close(fig)


def tramos(filas, normal, lo, hi):
    """[(R0, R1, estado)] a partir de los radios de cruce ordenados."""
    f = sorted(filas, key=lambda r: float(r["R_cruce"]))
    if not f:
        return [(lo, hi, normal)]
    k0, k1 = ("estado_menor_Rc", "estado_mayor_Rc") if "estado_menor_Rc" in f[0] else ("estado_menor_R", "estado_mayor_R")
    x = [lo] + [float(r["R_cruce"]) for r in f] + [hi]
    return [(x[i], x[i + 1], (f[i][k0] if i < len(f) else f[-1][k1])) for i in range(len(x) - 1)]


def fig_mapa(datos, out):
    C, H = leer(f"{datos}/cruces.csv"), leer(f"{datos}/pared_dura_cruces.csv")
    M = leer(f"{datos}/cruces_mc.csv")
    AT = ["Li", "Be", "B", "C", "N", "O", "F"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True)

    def n(est):                                   # numero de electrones 2s del estado
        if est.startswith("mc"):
            return 2
        return n2s(est) if " " in est and est.startswith("1s2") else int(est[2])
    for a, (tit, V, lo) in zip(ax, ((r"$V_0=1$ Ha", 1.0, 0.1), (r"$V_0=5$ Ha", 5.0, 0.1), (r"$V_0\to\infty$", None, 0.6))):
        for y, s in enumerate(AT):
            hf = [r for r in (H if V is None else C) if r["atomo"] == s and (V is None or float(r["V0"]) == V)]
            for x0, x1, e in tramos(hf, ORDEN[s] + " " + NORMAL[s], lo, 3.6):
                a.barh(y - 0.13, x1 - x0, left=x0, height=0.42, color=COL[n2s(e)], edgecolor="white", lw=1)
            if s in ("Be", "B", "C", "N", "O"):
                mc = [r for r in M if r["atomo"] == s and (r["V0"] == "inf" if V is None else r["V0"] != "inf" and float(r["V0"]) == V)]
                for x0, x1, e in tramos(mc, "mc", lo, 3.6):
                    a.barh(y + 0.22, x1 - x0, left=x0, height=0.18, color=COL[n(e)], edgecolor="white", lw=0.8)
        a.set_title(tit, fontsize=10); a.set_xlabel(r"$R_c$ ($a_0$)"); a.set_xlim(0, 3.6); a.grid(axis="y", visible=False)
        a.set_yticks(range(len(AT)), AT); a.tick_params(axis="y", length=0)
    ax[0].invert_yaxis()
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in (2, 1, 0)], [r"$2s^2$", r"$2s^1$", r"$2s^0$"], loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{out}/fig_mapa.pdf"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(sys.argv[2], exist_ok=True)
    for f in (fig_bases, fig_terminos, fig_mapa):
        try:
            f(sys.argv[1], sys.argv[2])
        except FileNotFoundError as e:
            print("falta", e.filename)
