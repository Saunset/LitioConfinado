# 1. El problema: un átomo en una cavidad

[Índice](README.md) · [Siguiente: lección 2](02_el_determinante.md)

**Al terminar podrás:**

- escribir el hamiltoniano del átomo confinado;
- decir qué controlan $R_c$ y $V_0$;
- usar el principio variacional con una función de prueba.

## La idea

Ponemos un átomo de litio en el centro de una esfera de radio $R_c$. Afuera de la esfera el potencial sube una altura $V_0$. Es un modelo sencillo de un átomo encerrado en una jaula molecular o sometido a presión. Como la pared tiene altura finita, los electrones pueden atravesarla.

```math
V_c(r)=\begin{cases}0, & r\lt R_c\\ V_0, & r\ge R_c\end{cases}
```

Usamos unidades atómicas de Hartree: $\hbar=m_e=e=4\pi\varepsilon_0=1$. Las longitudes quedan en radios de Bohr (0.529 Å) y las energías en Hartree (27.21 eV).

## El hamiltoniano

El litio tiene $Z=3$ y tres electrones:

```math
\hat H=\sum_{i=1}^{3}\Big[-\tfrac12\nabla_i^2-\frac{3}{r_i}+V_c(r_i)\Big]+\frac1{r_{12}}+\frac1{r_{13}}+\frac1{r_{23}}
```

Cada corchete actúa sobre un solo electrón y lo llamamos $\hat h(i)$. Las repulsiones $1/r_{ij}$ acoplan a los electrones, y por ellas el problema no tiene solución exacta.

## Empecemos con un solo electrón

Si quitamos dos electrones queda el ion Li²⁺. Con la función de prueba $`\psi=\sqrt{\zeta^3/\pi}\,e^{-\zeta r}`$ todas las integrales se pueden hacer:

```math
E(\zeta)=\frac{\zeta^2}{2}-3\zeta+V_0\,e^{-2x}\,(1+2x+2x^2),\qquad x=\zeta R_c
```

El primer término es la energía cinética, el segundo la atracción del núcleo y el tercero $V_0$ por la probabilidad de estar fuera. El **principio variacional** dice que $E(\zeta)$ nunca queda por debajo de la energía exacta, así que el mejor $\zeta$ es el que da la menor energía.

Sin pared, $dE/d\zeta=\zeta-3=0$ da $\zeta=3$ y $E=-4.5$ Hartree, que es el resultado exacto.

## Pruébalo

[`ejemplos/01_un_electron.py`](../ejemplos/01_un_electron.py)

```bash
python ejemplos/01_un_electron.py
```

Debe imprimir:

```text
V0 = 5 Hartree
  Rc     zeta        E
 10.0   3.0000   -4.500000
  2.0   3.0086   -4.497427
  1.0   3.2974   -4.255167
  0.5   3.8055   -2.835537
  0.3   3.7977   -1.173256
```

## En el código

- [`one_electron_matrices`](../codigo/litio_confinado_hf.py) calcula estos mismos términos para todas las parejas de funciones base.
- Los parámetros $R_c$ y $V_0$ son las opciones `--Rc` y `--V0` del programa principal.

## Comprueba que lo entendiste

¿Por qué crece $\zeta$ cuando la cavidad pasa de $R_c=2$ a $R_c=0.5$?

<details><summary>Respuesta</summary>

Un $\zeta$ mayor contrae el orbital y reduce la probabilidad de estar fuera, donde se paga $V_0$. Contraerlo aumenta la energía cinética, y el mínimo es el equilibrio entre las dos cosas.

</details>

Si $V_0\to\infty$, ¿sirve esta función de prueba?

<details><summary>Respuesta</summary>

No. Con una pared impenetrable la función debe ser cero en $R_c$, y una exponencial no lo es: el término de la pared sería infinito para cualquier $\zeta$.

</details>

## Para ver todas las cuentas

- Tesis: Secciones 2.1 a 2.3 y 2.5

---

[Índice](README.md) · [Siguiente: lección 2](02_el_determinante.md)
