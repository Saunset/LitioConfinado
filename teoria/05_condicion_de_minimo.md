# 5. La condición de mínimo y el ciclo autoconsistente

[Anterior: lección 4](04_base_e_integrales.md) · [Índice](README.md) · [Siguiente: lección 6](06_los_exponentes.md)

**Al terminar podrás:**

- explicar qué significa que la energía sea mínima respecto a los orbitales;
- decir por qué hay que repetir el cálculo varias veces;
- leer la matriz de Guest y Saunders.

## La idea

Con los exponentes fijos hay que encontrar los mejores coeficientes. No son libres: los orbitales deben seguir siendo ortonormales. Los cambios permitidos son **giros** que mezclan dos orbitales:

```math
\psi_i'=\cos\theta\,\psi_i+\sin\theta\,\psi_j,\qquad \psi_j'=-\sin\theta\,\psi_i+\cos\theta\,\psi_j
```

Estamos en el mínimo cuando ningún giro baja la energía, así que $dE/d\theta=0$ para todos.

## Caso fácil: $1s^22p$

Los dos orbitales están en bloques distintos. Basta resolver un problema de valores propios para cada uno:

```math
\mathbf F^{(1s)}\mathbf c_{1s}=\varepsilon_{1s}\mathbf S\,\mathbf c_{1s},\qquad \mathbf F^{(2p)}\mathbf c_{2p}=\varepsilon_{2p}\mathbf S\,\mathbf c_{2p}
```

La matriz de Fock $\mathbf F$ incluye la repulsión promedio de los otros electrones, que depende de los mismos coeficientes que buscamos. Por eso repetimos: suponemos unos orbitales, construimos $\mathbf F$, sacamos orbitales nuevos y volvemos a empezar hasta que ya no cambien. Ese es el **ciclo autoconsistente** (SCF).

## Caso difícil: $1s^22s$

Aquí los dos orbitales usan las mismas funciones base y tienen distinta ocupación. Si cada uno saliera de su propia matriz, no quedarían ortogonales. Guest y Saunders construyen **una sola** matriz cuyos elementos fuera de la diagonal son las derivadas de la energía en cada giro:

| | $1s$ | $2s$ | vacío |
|---|---|---|---|
| $1s$ | promedio | $F^\beta$ | promedio |
| $2s$ | $F^\beta$ | promedio | $F^\alpha$ |
| vacío | promedio | $F^\alpha$ | promedio |

Cada casilla usa el operador que siente el electrón que se mueve:

- Girar $1s$ con $2s$ no cambia a los dos electrones $\alpha$, que ya ocupan los dos orbitales. Solo mueve al $\beta$.
- Girar $2s$ con un orbital vacío solo mueve a un electrón $\alpha$.
- Girar $1s$ con uno vacío mueve a uno de cada espín, y queda el promedio de $F^\alpha$ y $F^\beta$.

Cuando la matriz es diagonal en esas casillas, todas las derivadas son cero y la energía es estacionaria.

## Pruébalo

[`ejemplos/05_guest_saunders.py`](../ejemplos/05_guest_saunders.py)

```bash
python ejemplos/05_guest_saunders.py
```

Debe imprimir:

```text
vuelta        E          R(1s,2s)
   0    -7.39806481    -9.12e-02
   1    -7.40182486    -7.43e-03
   2    -7.40184977    -6.17e-04
   3    -7.40184994    -5.13e-05
```

## En el código

- `coulomb` y `exchange` construyen las matrices $\mathbf J$ y $\mathbf K$.
- `_guest_saunders` llena la tabla de arriba y `scf_eav` repite el ciclo.
- El ciclo termina cuando la energía cambia menos de $10^{-10}$ Hartree y la densidad menos de $10^{-8}$. Las tres funciones están en [`litio_confinado_hf.py`](../codigo/litio_confinado_hf.py), y el [diagrama de flujo](../docs/diagrama_flujo.png) muestra el orden.

## Comprueba que lo entendiste

En la salida del ejemplo, ¿por qué la energía converge antes que el elemento $R(1s,2s)$?

<details><summary>Respuesta</summary>

Cerca del mínimo la energía es una parábola. Un error $\theta$ en los orbitales la cambia en orden $\theta^2$, mientras que la derivada cambia en orden $\theta$.

</details>

¿Basta que todas las derivadas sean cero para tener el mínimo?

<details><summary>Respuesta</summary>

No, también pasa en un máximo o en un punto silla. Por eso se ocupan los orbitales de menor energía, se prueban varios puntos de partida y se compara con el cálculo sin base.

</details>

## Para ver todas las cuentas

- [Del determinante a las ecuaciones que se minimizan](pdf/del_determinante_a_las_ecuaciones.pdf): Secciones 9 a 12, con las siete condiciones y un ejemplo a mano
- Tesis: Secciones 2.7, 2.8 y 3.5, y Apéndice C
- [La malla y la base de STO](pdf/malla_y_sto.pdf): Sección 9

---

[Anterior: lección 4](04_base_e_integrales.md) · [Índice](README.md) · [Siguiente: lección 6](06_los_exponentes.md)
