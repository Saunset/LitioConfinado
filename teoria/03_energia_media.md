# 3. La energía media de configuración

[Anterior: lección 2](02_el_determinante.md) · [Índice](README.md) · [Siguiente: lección 4](04_base_e_integrales.md)

**Al terminar podrás:**

- separar la parte angular de la radial;
- explicar de dónde sale el factor $1/3$ de $1s^22p$;
- escribir una sola expresión para las dos configuraciones.

## La idea

Una configuración como $1s^22p$ no es un solo estado: el electrón $2p$ puede tener $m=-1,0,1$ y espín $\alpha$ o $\beta$, así que hay seis determinantes. La **energía media de configuración** es el promedio de sus energías. En el litio los seis dan lo mismo, y el promedio es exacto.

## La parte angular

La repulsión se desarrolla en polinomios de Legendre:

```math
\frac1{r_{12}}=\sum_{k=0}^\infty\frac{r_{\lt}^k}{r_{\gt}^{k+1}}P_k(\cos\gamma)
```

Aquí $r_{\lt}$ y $r_{\gt}$ son el menor y el mayor de $r_1$ y $r_2$, y $\gamma$ es el ángulo entre ellos. Al integrar los ángulos casi todos los términos se anulan:

- en la parte directa solo queda $k=0$, con peso 1;
- en el intercambio entre un $1s$ y un $nl$ solo queda $k=l$, con peso

```math
w_l=\begin{pmatrix}0&l&l\\0&0&0\end{pmatrix}^2=\frac1{2l+1}
```

Para $2s$ es $w_0=1$ y para $2p$ es $w_1=1/3$. Las dos configuraciones quedan en una sola expresión:

```math
E_{av}=2I_{1s}+I_{nl}+F^0(1s,1s)+2F^0(1s,nl)-w_l\,G^l(1s,nl)
```

## Por qué importa el 1/3

Si se olvida ese factor, se resta tres veces el intercambio de $1s^22p$. El resultado deja de ser la energía de un determinante y puede quedar por debajo del límite de Hartree-Fock. Eso es lo que la tesis encontró en los valores de Özmen *et al.* para $1s^22p$ (Sección 4.3).

## Pruébalo

[`ejemplos/03_factor_un_tercio.py`](../ejemplos/03_factor_un_tercio.py)

```bash
python ejemplos/03_factor_un_tercio.py
```

Debe imprimir:

```text
1s-2p, m =  0:  k=0 0.000000   k=1 0.333333   k=2 -0.000000
1s-2p, m =  1:  k=0 0.000000   k=1 0.333333   k=2 0.000000
1s-2p, m = -1:  k=0 0.000000   k=1 0.333333   k=2 0.000000
1s-2s:          k=0 1.000000
```

## En el código

- [`three_j_000`](../codigo/litio_confinado_hf.py) calcula el símbolo 3-j con proyecciones cero.
- `w_exchange` lo eleva al cuadrado para obtener $w_l$.

## Comprueba que lo entendiste

¿Cuánto vale $w_l$ si el electrón de valencia está en $3d$?

<details><summary>Respuesta</summary>

$w_2=1/5$, y la integral de intercambio es $G^2(1s,3d)$.

</details>

¿Por qué en la parte directa solo sobrevive $k=0$?

<details><summary>Respuesta</summary>

La densidad del $1s$ es esférica. Al integrar $P_k(\cos\gamma)$ sobre todas las direcciones de un electrón se obtiene cero, salvo para $k=0$.

</details>

## Para ver todas las cuentas

- [Del determinante a las ecuaciones que se minimizan](pdf/del_determinante_a_las_ecuaciones.pdf): Sección 5, la integral angular a mano
- [La energía media de configuración del litio](pdf/energia_media_litio.pdf): solo para el litio
- [Momento angular y teorema de Wigner-Eckart](pdf/momento_angular_wigner_eckart.pdf): símbolos 3-j e integral de Gaunt
- [La energía media de configuración, según Cowan](pdf/energia_media_cowan.pdf): Sección 3, el caso general
- Tesis: Sección 2.8 y Apéndices A y C

---

[Anterior: lección 2](02_el_determinante.md) · [Índice](README.md) · [Siguiente: lección 4](04_base_e_integrales.md)
