# 6. La optimización de los exponentes

[Anterior: lección 5](05_condicion_de_minimo.md) · [Índice](README.md) · [Siguiente: lección 7](07_sin_funciones_base.md)

**Al terminar podrás:**

- explicar por qué se optimiza en dos niveles;
- decir para qué sirven las restricciones;
- reconocer un mínimo local.

## La idea

Los mejores exponentes dependen de la cavidad: si es pequeña, los orbitales deben ser compactos. El programa separa el problema en dos niveles:

```math
\min_{\mathbf C,\,\boldsymbol\zeta}E=\min_{\boldsymbol\zeta}\Big[\min_{\mathbf C}E(\mathbf C,\boldsymbol\zeta)\Big]
```

- **Adentro**, con los exponentes fijos, el ciclo SCF de la [lección 5](05_condicion_de_minimo.md) da los coeficientes.
- **Afuera**, un optimizador mueve los exponentes. Cada vez que prueba unos nuevos hay que repetir el ciclo completo.

## Las restricciones

Si dos exponentes casi coinciden, las dos funciones base son casi la misma y se pierden cifras. Por eso pedimos

```math
\zeta_k-\zeta_{k+1}\ge0.4,\qquad \lambda_{min}(\mathbf S)\ge10^{-7}
```

donde $\lambda_{min}$ es el menor valor propio de la matriz de traslape. En una restricción activa la derivada de la energía no tiene que ser cero: la energía solo bajaría si pudiéramos cruzarla.

## Los mínimos locales

La energía tiene varios mínimos como función de los exponentes. El método local, **SLSQP**, baja hasta el más cercano. Para no quedarnos en uno malo probamos tres caminos y conservamos la menor energía:

1. los exponentes óptimos del radio anterior;
2. una búsqueda global con **Evolución Diferencial**;
3. varios arranques en progresión geométrica, para $1s^22s$.

## El ejemplo

Con una función por orbital los coeficientes valen 1 y solo quedan $\zeta_1$ y $\zeta_2$. Se puede escribir toda la energía en unas líneas y ver cómo se contrae el $2p$ al encerrarlo.

## Pruébalo

[`ejemplos/06_exponentes.py`](../ejemplos/06_exponentes.py)

```bash
python ejemplos/06_exponentes.py
```

Debe imprimir:

```text
  V0   Rc    zeta_1s   zeta_2p        E
   0   50     2.6858    0.5229    -7.350396
   1    2     2.6603    1.3402    -6.696732
   5    2     2.6375    1.9961    -5.971086
```

## En el código

- `StateOptimizer.energy` es la función que se minimiza, `local_refine` llama a SLSQP y `global_search` a Evolución Diferencial.
- `_best_of` conserva el mejor resultado, `run_sweep` recorre los radios y `polish` los repasa. Todas están en [`litio_confinado_hf.py`](../codigo/litio_confinado_hf.py).

## Comprueba que lo entendiste

En el átomo libre, ¿por qué $\zeta_{2p}\approx0.52$ y no $1.5$?

<details><summary>Respuesta</summary>

Con $Z=3$ y sin los otros electrones sería $3/2$. Los dos electrones $1s$ apantallan casi por completo dos cargas del núcleo, y el $2p$ ve una carga cercana a 1, que da $1/2$.

</details>

Con $V_0=5$ y $R_c=2$ el ejemplo da $-5.971$ y la base de la tesis $-6.286$ Hartree. ¿Cuál es mejor?

<details><summary>Respuesta</summary>

La más baja, porque las dos son cotas superiores del límite de Hartree-Fock, que es $-6.321$. Una sola función no puede ser grande dentro de la cavidad y decaer rápido fuera.

</details>

## Para ver todas las cuentas

- [Del determinante a las ecuaciones que se minimizan](pdf/del_determinante_a_las_ecuaciones.pdf): Secciones 13 y 14
- [La malla y la base de STO](pdf/malla_y_sto.pdf): Secciones 10 y 11
- Tesis: Sección 3.5 y Apéndice F.4

---

[Anterior: lección 5](05_condicion_de_minimo.md) · [Índice](README.md) · [Siguiente: lección 7](07_sin_funciones_base.md)
