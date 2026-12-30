"""LaTeX tables of the English article, and the ground-state intervals with full correlation.

Usage: python tablas_articulo_en.py DATA_DIR OUT_DIR
Writes OUT_DIR/tab_*.tex and DATA_DIR/ci_estado_base.csv (used by figuras_articulo_en.py).
"""
import csv
import os
import sys

D, OUT = sys.argv[1:3]


def leer(n):
    p = f"{D}/{n}.csv"
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def tex(n, spec, head, rows, cap, label, pre="\\small"):
    with open(f"{OUT}/{n}.tex", "w") as f:
        f.write(f"\\begin{{table}}[tbp]\\centering{pre}\n\\caption{{{cap}}}\n\\label{{{label}}}\n\\begin{{tabular}}{{{spec}}}\\toprule\n{head}\\\\ \\midrule\n")
        f.write("\n".join(r if r.startswith("\\add") else r + r" \\" for r in rows) + "\n\\bottomrule\n\\end{tabular}\\end{table}\n")


def estado(c, t):
    c = "".join(x[:2] + (f"^{{{x[2:]}}}" if x[2:] not in ("", "1") else "") for x in c.split() if not (x == "1s2" and len(c.split()) > 1))
    return f"${c}\\,{{}}^{t[0]}\\mathrm{{{t[1]}}}$"


NOM = {"Li 2Se": ("1s2 2s1", "2S"), "Li 2Po": ("1s2 2p1", "2P"), "Be 1S": ("1s2 2s2", "1S"), "Be 3Po": ("1s2 2s1 2p1", "3P"),
       "Be 3Pe": ("1s2 2p2", "3P"), "B 2Po": ("1s2 2s2 2p1", "2P"), "B 4Pe": ("1s2 2s1 2p2", "4P"), "B 4So": ("1s2 2p3", "4S"),
       "C 3Pe": ("1s2 2s2 2p2", "3P"), "C 5So": ("1s2 2s1 2p3", "5S"), "N 4So": ("1s2 2s2 2p3", "4S"), "N 4Pe": ("1s2 2s1 2p4", "4P"),
       "N 2Po": ("1s2 2p5", "2P"), "O 1Se": ("1s2 2p6", "1S"), "O 3Pe": ("1s2 2s2 2p4", "3P"), "F 2Se": ("1s2 2s1 2p6", "2S"),
       "F 2Po": ("1s2 2s2 2p5", "2P")}
n2s = lambda c: next((int(x[2:]) for x in c.split() if x[:2] == "2s"), 0)
V = lambda x: r"\infty" if x == "inf" else f"{float(x):g}"

# --- changes of configuration: HF, two configurations, CI
hf = {}
for r in leer("cruces"):
    hf[r["atomo"], str(float(r["V0"])), r["estado_menor_Rc"], r["estado_mayor_Rc"]] = float(r["R_cruce"])
for r in leer("pared_dura_cruces"):
    hf[r["atomo"], "inf", r["estado_menor_R"], r["estado_mayor_R"]] = float(r["R_cruce"])


def norm(s):
    """Names used in cruces_mc.csv -> (configuration, term); 'mc XX' is the mixed state."""
    a, t = s.rsplit(" ", 1)
    return ("mc" if a == "mc" else a, t)


mc = [(r["atomo"], r["V0"], *norm(r["estado_menor_R"]), *norm(r["estado_mayor_R"]), float(r["R_cruce"])) for r in leer("cruces_mc")]
ci = {(r["atomo"], r["V0"], r["adentro"], r["afuera"]): r for r in leer("cruces_ci")}
CAD = {("Li", v): ["Li 2Se", "Li 2Po", "Li 2Se"] for v in ("1.0", "5.0")}
CAD |= {("Li", "inf"): ["Li 2Po", "Li 2Se"], ("Be", "5.0"): ["Be 1S", "Be 3Po", "Be 3Pe", "Be 1S"], ("Be", "inf"): ["Be 3Pe", "Be 1S"],
        ("B", "5.0"): ["B 2Po", "B 4Pe", "B 4So", "B 4Pe", "B 2Po"], ("B", "inf"): ["B 4So", "B 4Pe", "B 2Po"],
        ("C", "5.0"): ["C 3Pe", "C 5So", "C 3Pe"], ("C", "inf"): ["C 3Pe", "C 5So", "C 3Pe"],
        ("N", "5.0"): ["N 4So", "N 4Pe", "N 4So"], ("N", "inf"): ["N 2Po", "N 4Pe", "N 4So"],
        ("O", "inf"): ["O 1Se", "O 3Pe"], ("F", "inf"): ["F 2Se", "F 2Po"]}
rows, seg, prev = [], [], None
for (s, v), cad in CAD.items():
    edges = []
    for a, b in zip(cad, cad[1:]):
        r = ci.get((s, v, a, b))
        x = r and (r["R_cruce"] or r["R_valencia"])
        edges.append(float(x) if x else None)
    e = [0.0] + edges + [99.0]
    for q, x0, x1 in zip(cad, e, e[1:]):
        if x0 is not None and x1 is not None:
            n = 0 if (s, v, q, x0) == ("C", "inf", "C 3Pe", 0.0) else n2s(NOM[q][0])
            seg.append(dict(atomo=s, V0=v, R0=x0, R1=x1, n2s=n, estado=q))
    if prev and prev != s:
        rows.append(r"\addlinespace")
    for i, (a, b, x) in enumerate(zip(cad, cad[1:], edges)):
        A, B = NOM[a], NOM[b]
        if (s, v, i) == ("C", "inf", 0):                 # dominant configuration of the inner 3P state
            A = ("1s2 2p4", "3P")
        h = hf.get((s, v, " ".join(A), " ".join(B)))
        ks = lambda st, c, t: t == st[1] and (c == "mc" or int(c[2]) == n2s(st[0]))
        m = [q[-1] for q in mc if q[0] == s and q[1] == v and ks(NOM[a], q[2], q[3]) and ks(B, q[4], q[5])]
        m = h if s == "Li" else (m[0] if m else None)
        r = ci.get((s, v, a, b)); va = r and r["R_valencia"]
        f = lambda z: f"{float(z):.3f}" if z not in (None, "") else "--"
        rows.append(f"{s if prev != s else ''} & ${V(v) if i == 0 else ''}$ & {estado(*A)} & {estado(*B)} & {f(h)} & {f(m)} & {f(va) if s != 'Li' else '--'} & {f(x)}".replace("$$", ""))
        prev = s
tex("tab_changes", "lclllrrr".replace("lll", "ll") + "r", r" & $\Vo$ & smaller $\Rc$ & larger $\Rc$ & HF & 2-conf. & valence & all", rows,
    r"Radii (bohr) at which the ground state changes. ``2-conf.'' includes the mixing $2s^2\leftrightarrow2p^2$ (for Li, which has no $2s^2$ pair, it is the HF value). "
    r"The last two columns correlate the $n=2$ electrons with $1s^2$ frozen, and all the electrons, with configuration interaction for Li to C and coupled cluster for N, O and F. "
    r"A dash means that the change does not occur between these two states at that level, or that it was not computed. "
    r"In Hartree--Fock, Be changes between $2p^2$ and $2s2p$ at 1.844 ($\Vo=5$) and 2.184 (hard wall), and between $2s2p$ and $2s^2$ at 2.524 and 2.851. O goes from $2p^6$ to $2s2p^5$ at 1.013 and to $2s^22p^4$ at 1.102.", "tab:changes")
gap = {}
for r in leer("brechas_pared"):
    gap.setdefault((r["ground"], str(float(r["V0"]))), []).append(float(r["total_mHa"]))
for (q, v), g in gap.items():                       # no change: the free ground state at every radius
    assert min(g) > 0
    seg.append(dict(atomo=q.split()[0], V0=v, R0=0.0, R1=99.0, n2s=n2s(NOM[q][0]), estado=q))
with open(f"{D}/ci_estado_base.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["atomo", "V0", "R0", "R1", "n2s", "estado"]); w.writeheader(); w.writerows(seg)

# --- HF changes, complete list
rows, last = [], None
for (s, v, a, b), x in hf.items():
    f = lambda q: estado(*q.rsplit(" ", 1))
    rows.append((["Li", "Be", "B", "C", "N", "O", "F"].index(s), float(v), x, s, v, f(a), f(b)))
rows.sort(); ou = []
for _, _, x, s, v, a, b in rows:
    if last and last[0] != s:
        ou.append(r"\addlinespace")
    ou.append(f"{s if not last or last[0] != s else ''} & {'$' + V(v) + '$' if last != (s, v) else ''} & {a} & {b} & {x:.3f}"); last = (s, v)
tex("tab_hf", "lcllr", r" & $\Vo$ & smaller $\Rc$ & larger $\Rc$ & $R$", ou, r"All changes of the Hartree--Fock ground state (bohr) for $\Vo=1$, 5 and $\infty$.", "tab:hf", "\\footnotesize")

# --- energies
T = {(r["atomo"], float(r["V0"]) if r["Rc"] != "inf" else 0.0, r["Rc"], r["config"], r["termino"]): r for r in leer("terminos")}
E = lambda *k: float(T[k]["E"])
ST = {"He": [("1s2", "1S")], "Li": [("1s2 2s1", "2S"), ("1s2 2p1", "2P")], "Be": [("1s2 2s2", "1S"), ("1s2 2s1 2p1", "3P"), ("1s2 2p2", "3P")],
      "B": [("1s2 2s2 2p1", "2P"), ("1s2 2s1 2p2", "4P"), ("1s2 2p3", "4S")], "C": [("1s2 2s2 2p2", "3P"), ("1s2 2s1 2p3", "5S"), ("1s2 2p4", "3P")],
      "N": [("1s2 2s2 2p3", "4S"), ("1s2 2s1 2p4", "4P")], "O": [("1s2 2s2 2p4", "3P"), ("1s2 2s1 2p5", "3P")],
      "F": [("1s2 2s2 2p5", "2P"), ("1s2 2s1 2p6", "2S")], "Ne": [("1s2 2s2 2p6", "1S")]}
RR = [(1.0, "1.0"), (1.0, "2.0"), (1.0, "3.0"), (5.0, "0.7"), (5.0, "1.0"), (5.0, "2.0"), (5.0, "3.0")]
rows = []
for s, L in ST.items():
    lib = [E(s, 0.0, "inf", *q) for q in L]
    val = [[E(s, v, r, *q) for v, r in RR] for q in L]
    for i, q in enumerate(L):
        c = []
        for j, x in enumerate(val[i]):
            t = f"{x:.4f}"; c.append(f"$\\mathbf{{{t}}}$" if len(L) > 1 and x == min(w[j] for w in val) else f"${t}$")
        rows.append(f"{s if i == 0 else ''} & {estado(*q)} & ${lib[i]:.4f}$ & " + " & ".join(c))
    rows.append(r"\addlinespace[2pt]")
tex("tab_energies", "@{}llr@{\\enspace}rrr@{\\enspace}rrrr@{}", r" & & & \multicolumn{3}{c}{$\Vo=1$, $\Rc$} & \multicolumn{4}{c}{$\Vo=5$, $\Rc$}\\ & state & free & 1 & 2 & 3 & 0.7 & 1 & 2 & 3",
    rows[:-1], r"Hartree--Fock-limit energies (hartree) of the free ground state and of the states that compete with it. The lowest one at each radius is in bold.", "tab:energies", "\\scriptsize\\setlength{\\tabcolsep}{3.5pt}")

# --- basis errors
R = leer("bases_convergencia"); B = [("global5", "global, 5"), ("global10", "global, 10"), ("global14", "global, 14"), ("sep5+5", "split, 5+5"), ("sep8+4", "split, 8+4")]
rows = []
for b, n in B:
    c = []
    for v in (1.0, 5.0):
        for x in (1.0, 2.0, 4.0):
            z = [float(r["error_mHa"]) for r in R if r["base"] == b and float(r["V0"]) == v and float(r["Rc"]) == x]
            m = max(z); c.append(f"{m:.2g}" if m < 0.95 else f"{m:.1f}")
    rows.append(n + " & " + " & ".join(c))
tex("tab_basis", "lrrrrrr", r" & \multicolumn{3}{c}{$\Vo=1$, $\Rc$} & \multicolumn{3}{c}{$\Vo=5$, $\Rc$}\\ basis & 1 & 2 & 4 & 1 & 2 & 4", rows,
    r"Largest error among the nine atoms (mhartree) with respect to the Hartree--Fock limit.", "tab:basis")

# --- free gaps
hfl = {"Li": (("1s2 2s1", "2S"), ("1s2 2p1", "2P")), "Be": (("1s2 2s2", "1S"), ("1s2 2s1 2p1", "3P")), "B": (("1s2 2s2 2p1", "2P"), ("1s2 2s1 2p2", "4P")),
       "C": (("1s2 2s2 2p2", "3P"), ("1s2 2s1 2p3", "5S")), "N": (("1s2 2s2 2p3", "4S"), ("1s2 2s1 2p4", "4P"))}
MC = {"Be": 105.3, "B": 109.7, "C": 106.8}          # correlacion_valencia.py, free atom
rows = []
for r in leer("brechas_libre"):
    s = r["ground"].split()[0]; a, b = hfl[s]
    h = (E(s, 0.0, "inf", *b) - E(s, 0.0, "inf", *a)) * 1e3
    co = float(r["core_mHa"])
    rows.append(f"{s} & {estado(*a)} $\\to$ {estado(*b)} & {h:.1f} & {MC.get(s) or '--'} & " + ("--" if s == "Li" else f"{float(r['valence_mHa']):.1f}") +
                " & " + ("--" if s == "N" else f"{float(r['total_mHa']):.1f}") + f" & {float(r['NIST_mHa']):.1f}")
tex("tab_free", "llrrrrr", r" & excitation & HF & 2-conf. & valence & all & exp. \cite{nist}", rows,
    r"Excitation energies of the free atoms (mhartree). Experimental values are averaged over $J$.", "tab:free")

# --- comparison with Rodriguez-Bautista et al.
C = leer("comparacion_rodriguez"); rows = []
SEL = [("He", "0.5", "2018"), ("He", "5.0", "2015"), ("Li", "0.5", "2018"), ("Be", "0.5", "2018"), ("Be", "0.5", "2015"), ("Ne", "0.5", "2018"), ("Ne", "0.0", "2015")]
for s, u, y in SEL:
    k = 0
    for r in C:
        if r["atomo"] == s and str(float(r["U0"])) == u and r["fuente"] == y and not (s == "Ne" and r["Rc"] == "0.7"):
            rows.append(f"{s if k == 0 else ''} & {('$' + f'{float(u):g}' + '$') if k == 0 else ''} & {('\\cite{rodriguez' + y + '}') if k == 0 else ''} & {float(r['Rc']):g} & ${float(r['E_pub']):.4f}$ & ${float(r['E']):.4f}$ & ${float(r['dif_mHa']):.2f}$".replace("$-0.00$", "$0.00$"))
            k += 1
    rows.append(r"\addlinespace[2pt]")
tex("tab_rb", "lclrrrr", r" & $U_0$ (hartree) & ref. & $\Rc$ & published & this work & diff.", rows[:-1],
    r"Energies (hartree) of the model of Rodriguez-Bautista \emph{et al.}, Eq.~\eqref{eq:rb}, computed with our program, and the published values. The last column is published minus ours, in mhartree. $U_0$ is the height that reproduces the published energies (see text).", "tab:rb", "\\footnotesize")
