# 7. Resolver sin funciones base

[Anterior: lección 6](06_los_exponentes.md) · [Índice](README.md) · [Siguiente: lección 8](08_presion_y_entropia.md)

**Al terminar podrás:**

- escribir la ecuación radial;
- explicar qué error tiene la base y cuál la malla;
- decir qué pasa con la función de onda en la pared.

## La idea

La base limita la forma de los orbitales. Para saber cuánto error deja, resolvemos las mismas ecuaciones sin suponer ninguna forma, guardando el valor del orbital en muchos puntos. El resultado es el **límite de Hartree-Fock**, la menor energía posible con un determinante.

## La ecuación radial

Con $\psi=\frac{u(r)}{r}Y_{lm}$, para un electrón queda

```math
-\frac12u''+\Big[\frac{l(l+1)}{2r^2}-\frac3r+V_c(r)\Big]u=E\,u
```

En puntos separados por $h$ la segunda derivada se aproxima con los vecinos,

```math
u''(r_i)\approx\frac{u_{i+1}-2u_i+u_{i-1}}{h^2}
```

y la ecuación se convierte en un problema de matrices. En Hartree-Fock se agregan la repulsión promedio y el intercambio, y hay que iterar como en la [lección 5](05_condicion_de_minimo.md).

## La pared

En $R_c$ el potencial da un salto. La función $u$ y su derivada $u'$ son continuas, pero la segunda derivada salta:

```math
u''(R_c^+)-u''(R_c^-)=2V_0\,u(R_c)
```

Los STO son suaves en todo el espacio y no pueden dar ese salto. Por eso la base falla más con la barrera alta.

## Los dos programas de la tesis

- **Malla logarítmica:** usa $x=\ln r$ para tener muchos puntos cerca del núcleo, y una fórmula de cinco puntos para la derivada.
- **Elementos finitos:** usa polinomios por tramos, con una frontera justo en la pared. Es independiente de la malla, y los dos coinciden en $10^{-5}$ Hartree.

![Error de la base](../figuras/fig_6_error_base.png)

*Diferencia entre las energías con base y el límite de Hartree-Fock (Figura 4.3 de la tesis).*

## Pruébalo

[`ejemplos/07_sin_base.py`](../ejemplos/07_sin_base.py)

```bash
python ejemplos/07_sin_base.py
```

Debe imprimir:

```text
V0 = 5
  Rc    una función     sin base     diferencia
 2.0     -4.497427    -4.498459     0.001032
 1.0     -4.255167    -4.323596     0.068429
 0.5     -2.835537    -2.958108     0.122571
 0.3     -1.173256    -1.205360     0.032104
```

## En el código

- La malla está en [`codigo/malla/hf_litio_confinado.py`](../codigo/malla/hf_litio_confinado.py). Para un punto: `python codigo/malla/hf_litio_confinado.py --Rc 2 --V0 5`.
- Los elementos finitos están en [`codigo/elementos_finitos/gridhf.py`](../codigo/elementos_finitos/gridhf.py).

## Comprueba que lo entendiste

En el ejemplo la energía con una función siempre es mayor. ¿Es casualidad?

<details><summary>Respuesta</summary>

No. Es el principio variacional: la función de prueba es un caso particular de todas las funciones que permite la malla.

</details>

¿Por qué la diferencia con $R_c=2$ es mucho menor que con $R_c=0.5$?

<details><summary>Respuesta</summary>

El orbital $1s$ del ion mide cerca de $1/3$ de radio de Bohr. Con $R_c=2$ casi no toca la pared y la exponencial es muy buena; con $R_c=0.5$ la pared lo deforma.

</details>

## Para ver todas las cuentas

- [La malla y la base de STO](pdf/malla_y_sto.pdf): Secciones 3 a 6
- [Del determinante a las ecuaciones que se minimizan](pdf/del_determinante_a_las_ecuaciones.pdf): Secciones 15 a 17
- Tesis: Secciones 3.7 y 4.3, y Apéndice D

---

[Anterior: lección 6](06_los_exponentes.md) · [Índice](README.md) · [Siguiente: lección 8](08_presion_y_entropia.md)
