# 4. La base de Slater y las integrales

[Anterior: lección 3](03_energia_media.md) · [Índice](README.md) · [Siguiente: lección 5](05_condicion_de_minimo.md)

**Al terminar podrás:**

- escribir un orbital como combinación de funciones base;
- distinguir coeficientes y exponentes;
- comprobar una integral cerrada con una numérica.

## La idea

No conocemos la forma de los orbitales. Los escribimos como combinaciones de funciones conocidas, los **orbitales tipo Slater** (STO), y lo que queda por encontrar son números:

```math
\psi_{1s}(\mathbf r)=\sum_{\mu=1}^{5}C_{\mu,1s}\,\phi_\mu(\mathbf r),\qquad \phi_\mu(\mathbf r)=\frac{\zeta_\mu^{3/2}}{\sqrt\pi}\,e^{-\zeta_\mu r}
```

- Los **coeficientes** $C_{\mu,i}$ dicen cuánto hay de cada función.
- Los **exponentes** $\zeta_\mu$ dicen qué tan compacta es cada una.

La tesis usa cinco funciones $s$ y, para $2p$, cinco funciones $p$.

## Un electrón

Con $A=\zeta_\mu+\zeta_\nu$, todo sale de $\int_0^\infty r^ke^{-Ar}dr=k!/A^{k+1}$. Para funciones $s$:

```math
S_{\mu\nu}=\frac{8(\zeta_\mu\zeta_\nu)^{3/2}}{A^3},\qquad
T_{\mu\nu}=\frac{4(\zeta_\mu\zeta_\nu)^{5/2}}{A^3},\qquad
V^{nuc}_{\mu\nu}=-\frac{12(\zeta_\mu\zeta_\nu)^{3/2}}{A^2}
```

La pared corta la integral en $R_c$:

```math
V^{conf}_{\mu\nu}=4(\zeta_\mu\zeta_\nu)^{3/2}\,V_0\,e^{-AR_c}\Big(\frac{R_c^2}{A}+\frac{2R_c}{A^2}+\frac2{A^3}\Big)
```

## Dos electrones

Para cuatro funciones $s$, con $A=\zeta_\mu+\zeta_\nu$ del electrón 1 y $B=\zeta_\lambda+\zeta_\sigma$ del electrón 2:

```math
R^0(\mu\nu;\lambda\sigma)=\frac{32(\zeta_\mu\zeta_\nu\zeta_\lambda\zeta_\sigma)^{3/2}(A^2+3AB+B^2)}{A^2B^2(A+B)^3}
```

Con esto la energía ya no tiene integrales: es una función de los coeficientes, los exponentes, $R_c$ y $V_0$.

## Pruébalo

[`ejemplos/04_integrales.py`](../ejemplos/04_integrales.py)

```bash
python ejemplos/04_integrales.py
```

Debe imprimir:

```text
                  fórmula        numérica
traslape        0.746232004    0.746232004
confinamiento   0.069985069    0.069985069
repulsión R0    0.402048680    0.402048680
```

## En el código

- `Basis` guarda los exponentes y las normalizaciones.
- `one_electron_matrices` calcula $S$, $T$, $V^{nuc}$ y $V^{conf}$. `radial_eri` calcula las $R^k$.
- Todas están en [`litio_confinado_hf.py`](../codigo/litio_confinado_hf.py), y [`pruebas.py`](../codigo/pruebas.py) las compara con resultados exactos.

## Comprueba que lo entendiste

¿Cuánto vale $S_{\mu\mu}$ y por qué?

<details><summary>Respuesta</summary>

Uno. Con los dos exponentes iguales, $8\zeta^3/(2\zeta)^3=1$: cada función base está normalizada.

</details>

¿Qué pasa con $V^{conf}$ cuando $R_c\to0$?

<details><summary>Respuesta</summary>

Queda $`V_0\,S_{\mu\nu}`$. La pared cubre todo el espacio y solo suma $V_0$ a la energía de cada electrón.

</details>

## Para ver todas las cuentas

- [Del determinante a las ecuaciones que se minimizan](pdf/del_determinante_a_las_ecuaciones.pdf): Secciones 6 a 8, con todas las integrales paso a paso
- [La malla y la base de STO](pdf/malla_y_sto.pdf): Sección 7
- Tesis: Secciones 3.1 a 3.4 y Apéndice B

---

[Anterior: lección 3](03_energia_media.md) · [Índice](README.md) · [Siguiente: lección 5](05_condicion_de_minimo.md)
