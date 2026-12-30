"""Figures of the English article.  Usage: python figuras_articulo_en.py DATA_DIR OUT_DIR"""
import sys

import matplotlib.pyplot as plt
import numpy as np

from figuras_articulo import ATOMOS, COL, INK, INK2, NORMAL, ORDEN, lab, leer, n2s, tramos

LEG = [r"$2s^2$", r"$2s^1$", r"$2s^0$"]


def fig_basis(d, out):
    R = leer(f"{d}/bases_convergencia.csv")
    B = [("global5", "global, 5", "#9cc4f3", "o"), ("global10", "global, 10", "#5a9de8", "s"), ("global14", "global, 14", "#1b5fae", "D"),
         ("sep5+5", "split, 5+5", "#f8a77c", "^"), ("sep8+4", "split, 8+4", "#c9500f", "v")]
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.1), sharey=True)
    for a, V in zip(ax, (1.0, 5.0)):
        for k, (b, l, c, m) in enumerate(B):
            y = [max(float(r["error_mHa"]) for r in R if r["atomo"] == s and float(r["V0"]) == V and r["base"] == b) for s in ATOMOS]
            a.plot(np.arange(9) + (k - 2) * 0.09, np.clip(y, 1e-3, None), m, color=c, ms=5.5, mec="white", mew=0.6, label=l)
        a.set_yscale("log"); a.set_xticks(range(9), ATOMOS); a.set_title(f"$V_0={V:g}$", fontsize=10); a.grid(axis="x", visible=False)
    ax[0].set_ylabel("largest error (mhartree)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=8.5, handletextpad=0.1, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{out}/fig_basis.pdf"); plt.close(fig)


def fig_gaps(d, out, V=5.0):
    D = {}
    for r in leer(f"{d}/terminos.csv"):
        if r["Rc"] != "inf" and float(r["V0"]) == V and r["termino"] != "media":
            D.setdefault(r["atomo"], {}).setdefault((r["config"], r["termino"]), {})[float(r["Rc"])] = float(r["E"])
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 5.4))
    for a, s in zip(ax.flat, ("Be", "B", "C", "N")):
        ref = D[s][(ORDEN[s], NORMAL[s])]
        base = {min(D[s], key=lambda k: D[s][k][x]) for x in ref}
        R = np.array([x for x in sorted(ref) if x <= 4]); fin = []
        # only the states that are lowest somewhere, plus the free ground state
        for k in sorted(base | {(ORDEN[s], NORMAL[s])}):
            y = np.array([D[s][k][x] - ref[x] for x in R])
            a.plot(R, y, color=COL[n2s(k[0])], lw=2); fin.append((y[-1], lab(*k)))
        fin.sort(); lo, hi = a.get_ylim(); a.set_ylim(lo, hi); ys = []
        for y, _ in fin:
            ys.append(max(y, ys[-1] + 0.085 * (hi - lo)) if ys else y)
        for y0, (y, l) in zip(ys, fin):
            a.annotate(l, (4, y), xytext=(4.12, y0), fontsize=8, va="center", annotation_clip=False,
                       arrowprops=dict(arrowstyle="-", color=INK2, lw=0.4, shrinkA=0, shrinkB=0))
        a.set_xlim(0, 4); a.set_title(s, fontsize=10, loc="left"); a.set_xlabel(r"$R_{\rm c}$ (bohr)")
    for a in ax[:, 0]:
        a.set_ylabel(r"$\Delta E$ (hartree)")
    fig.legend([plt.Line2D([], [], color=COL[k]) for k in (2, 1, 0)], LEG, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.045, 0.98, 1), w_pad=2.8); fig.savefig(f"{out}/fig_gaps.pdf"); plt.close(fig)


def fig_map(d, out):
    HF = leer(f"{d}/cruces.csv"); HW = leer(f"{d}/pared_dura_cruces.csv"); CI = leer(f"{d}/ci_estado_base.csv")
    AT = ["Li", "Be", "B", "C", "N", "O", "F"]
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 3.5), sharey=True)
    for a, (tit, V, lo) in zip(ax, ((r"$V_0=1$", 1.0, 0.1), (r"$V_0=5$", 5.0, 0.1), (r"$V_0\to\infty$", None, 0.9))):
        for y, s in enumerate(AT):
            hf = [r for r in (HW if V is None else HF) if r["atomo"] == s and (V is None or float(r["V0"]) == V)]
            for x0, x1, e in tramos(hf, ORDEN[s] + " " + NORMAL[s], lo, 3.6):
                a.barh(y - 0.13, x1 - max(x0, lo), left=max(x0, lo), height=0.42, color=COL[n2s(e)], edgecolor="white", lw=1)
            for r in CI:
                if r["atomo"] == s and r["V0"] == ("inf" if V is None else str(V)):
                    x0, x1 = max(float(r["R0"]), lo), min(float(r["R1"]), 3.6)
                    a.barh(y + 0.22, x1 - x0, left=x0, height=0.18, color=COL[int(r["n2s"])], edgecolor="white", lw=0.8)
        a.set_title(tit, fontsize=10); a.set_xlabel(r"$R_{\rm c}$ (bohr)"); a.set_xlim(0, 3.6); a.grid(axis="y", visible=False)
        a.set_yticks(range(len(AT)), AT); a.tick_params(axis="y", length=0)
    ax[0].invert_yaxis()
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in (2, 1, 0)], LEG, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{out}/fig_map.pdf"); plt.close(fig)


if __name__ == "__main__":
    for f in (fig_basis, fig_gaps, fig_map):
        f(*sys.argv[1:3])
