# Glosario: símbolos y nombres en el código

[Índice](README.md)

Todo está en unidades atómicas de Hartree.

| Símbolo | Qué es | En `litio_confinado_hf.py` |
|---|---|---|
| $R_c$, $V_0$ | Radio de la cavidad y altura de la pared | `Rc`, `V0` |
| $\psi_{1s}$, $\psi_{nl}$ | Orbital interno y orbital de valencia ($2s$ o $2p$) | coeficientes `c1` y `c2` |
| $\phi_\mu$ | Función base número $\mu$ | `Basis.radial` |
| $\zeta_\mu$ | Exponente de $\phi_\mu$ | `zeta_s`, `zeta_p`; `zeta_2s` y `zeta_2p` en los CSV |
| $C_{\mu,i}$ | Coeficiente de $\phi_\mu$ en el orbital $i$ | `C` |
| $\mathbf S$ | Matriz de traslape | `S` |
| $\mathbf H$ | Cinética, núcleo y pared de un electrón | `T + Vn + Vc` |
| $R^k(\mu\nu;\lambda\sigma)$ | Integral radial de dos electrones | `Rk` |
| $F^0$, $G^l$ | Repulsión directa y de intercambio entre orbitales | salen de `coulomb` y `exchange` |
| $w_l$ | Peso del intercambio, $1/(2l+1)$ | `w_exchange` |
| $F^\alpha$, $F^\beta$ | Operadores de Fock de cada espín | `Fa`, `Fb` |
| $\varepsilon_{1s}$, $\varepsilon_{nl}$ | Energías orbitales | `eps1`, `eps2` |
| $E_{av}$ | Energía media de configuración | `E`; `E_2s` y `E_2p` en los CSV |
| $P_{out}$ | Probabilidad de estar fuera de la cavidad | `Pout_*` |
| $S_r$, $S_p$ | Entropías de Shannon en posiciones y en momentos | `S_*`, `Sp_*` |

**Siglas**

- **HF**, Hartree-Fock: la mejor energía con un solo determinante.
- **STO**, orbital tipo Slater: la función base $r^{n-1}e^{-\zeta r}$.
- **SCF**, campo autoconsistente: el ciclo que repite el cálculo hasta que los orbitales no cambian.
- **SLSQP**, programación cuadrática secuencial: el optimizador local de los exponentes.
- **Límite de Hartree-Fock**: la energía de HF sin el error de la base.
