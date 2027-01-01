# 2. El determinante de Slater y su energía

[Anterior: lección 1](01_el_problema.md) · [Índice](README.md) · [Siguiente: lección 3](03_energia_media.md)

**Al terminar podrás:**

- escribir el determinante de $1s^22s$;
- explicar por qué solo hay un término de intercambio;
- obtener la energía contando productos.

## La idea

Los electrones son fermiones: al intercambiar dos, la función de onda cambia de signo. Un determinante cumple eso solo, porque cambia de signo al intercambiar dos renglones. Con los tres espín-orbitales ocupados de $1s^22s$:

```math
\Phi=\frac1{\sqrt6}\begin{vmatrix}
\psi_{1s}(\mathbf r_1)\alpha(1)&\psi_{1s}(\mathbf r_1)\beta(1)&\psi_{2s}(\mathbf r_1)\alpha(1)\\
\psi_{1s}(\mathbf r_2)\alpha(2)&\psi_{1s}(\mathbf r_2)\beta(2)&\psi_{2s}(\mathbf r_2)\alpha(2)\\
\psi_{1s}(\mathbf r_3)\alpha(3)&\psi_{1s}(\mathbf r_3)\beta(3)&\psi_{2s}(\mathbf r_3)\alpha(3)
\end{vmatrix}
```

## La energía

El determinante tiene 6 términos, y $\langle\Phi|\hat H|\Phi\rangle$ tiene $6\times6=36$ productos. La mayoría es cero porque los orbitales y los espines son ortonormales. Lo que queda es

```math
E(1s^22s)=2I_{1s}+I_{2s}+F^0(1s,1s)+2F^0(1s,2s)-G^0(1s,2s)
```

- $I_i=\langle\psi_i|\hat h|\psi_i\rangle$ es la energía de un electrón solo. Hay una por electrón.
- $F^0(i,j)$ es la repulsión **directa** entre dos nubes de carga. Hay tres parejas de electrones: una de $1s$ con $1s$ y dos de $1s$ con $2s$.
- $G^0(1s,2s)$ es el **intercambio**. Solo aparece entre electrones con el mismo espín, y aquí hay una sola pareja así, $1s\alpha$ con $2s\alpha$.

El intercambio baja la energía porque el determinante es cero cuando dos electrones del mismo espín están en el mismo punto. Por eso se evitan y se repelen menos.

## Pruébalo

[`ejemplos/02_determinante.py`](../ejemplos/02_determinante.py)

```bash
python ejemplos/02_determinante.py
```

Debe imprimir:

```text
+2  <1s|h|1s>
+1  <2s|h|2s>
+1  directa  1s-1s
+2  directa  1s-2s
-1  intercambio  1s-2s
```

## En el código

- El programa no construye el determinante. Empieza directamente en esta expresión de la energía, en [`scf_eav`](../codigo/litio_confinado_hf.py).

## Comprueba que lo entendiste

¿Cuántas parejas de electrones hay en total y cuántas tienen el mismo espín?

<details><summary>Respuesta</summary>

Tres parejas, y solo una con el mismo espín. Por eso hay tres términos $F^0$ y un término $G^0$.

</details>

¿Qué le pasa al determinante si los dos electrones $1s$ tienen espín $\alpha$?

<details><summary>Respuesta</summary>

Dos columnas quedan iguales y el determinante es cero. Es el principio de exclusión de Pauli.

</details>

## Para ver todas las cuentas

- [Del determinante a las ecuaciones que se minimizan](pdf/del_determinante_a_las_ecuaciones.pdf): Secciones 3 y 4, con los 36 productos
- Tesis: Secciones 2.4 a 2.6
- [La energía media de configuración, según Cowan](pdf/energia_media_cowan.pdf): Sección 2, con las reglas de Slater-Condon

---

[Anterior: lección 1](01_el_problema.md) · [Índice](README.md) · [Siguiente: lección 3](03_energia_media.md)
