# 8. Propiedades: presión y entropía

[Anterior: lección 7](07_sin_funciones_base.md) · [Índice](README.md) · [Siguiente: lección 9](09_resultados.md)

**Al terminar podrás:**

- calcular la presión de dos formas independientes;
- explicar qué mide la entropía de Shannon;
- comprobar la desigualdad entrópica.

## Dónde está el electrón

Con los orbitales calculamos el radio medio $\langle r\rangle$ y la probabilidad de estar fuera de la cavidad,

```math
P_{out}=\int_{R_c}^\infty u(r)^2\,dr
```

## La presión

Achicar la cavidad cuesta energía, y ese costo es una presión sobre la pared:

```math
P=-\frac{dE}{dV}=-\frac{1}{4\pi R_c^2}\frac{dE}{dR_c}
```

El teorema de Hellmann-Feynman da otro camino, que solo usa la densidad en la pared. Como lo único que depende de $R_c$ en el hamiltoniano es $V_c$,

```math
P=V_0\,\rho(R_c)
```

Que los dos caminos coincidan es una prueba de que el cálculo está bien hecho.

## La entropía de Shannon

Mide qué tan extendida está una densidad:

```math
S_r=-\int\rho(\mathbf r)\ln\rho(\mathbf r)\,d\mathbf r
```

Al comprimir un orbital $S_r$ baja. En el espacio de momentos pasa lo contrario: la densidad se extiende y $S_p$ sube. Las dos no pueden ser pequeñas a la vez, por la desigualdad de Białynicki-Birula y Mycielski:

```math
S_r+S_p\ge3(1+\ln\pi)\approx6.434
```

Es una versión más fuerte del principio de incertidumbre. En el ejemplo se ve que, para el $1s$ hidrogenoide, $S_r$ y $S_p$ cambian con $Z$ pero su suma no.

## Pruébalo

[`ejemplos/08_presion_y_entropia.py`](../ejemplos/08_presion_y_entropia.py)

```bash
python ejemplos/08_presion_y_entropia.py
```

Debe imprimir:

```text
V0 = 5        V0*rho(Rc)    -dE/dRc/(4 pi Rc^2)
Rc = 1.0       0.062483       0.062967
Rc = 0.5       2.036910       2.043519

Orbital 1s con exponente Z:   S_r       S_p      suma
Z = 1.0                    4.1447    2.4219    6.5666
Z = 3.0                    0.8489    5.7177    6.5666
Cota 3(1 + ln pi)                            6.4342
```

## En el código

- `build_row` calcula todas las propiedades de un radio y `shannon_entropies` las entropías.
- `Basis.momentum` da la transformada de Fourier analítica de los STO. Las tres están en [`litio_confinado_hf.py`](../codigo/litio_confinado_hf.py).

## Comprueba que lo entendiste

¿Puede ser negativa $S_r$?

<details><summary>Respuesta</summary>

Sí. Si la densidad es mayor que 1 en una región importante, $-\rho\ln\rho$ es negativo ahí. Pasa con orbitales muy compactos. La desigualdad es sobre la suma, no sobre cada una.

</details>

¿Por qué las dos presiones del ejemplo difieren cerca de 1%?

<details><summary>Respuesta</summary>

La derivada se aproxima con radios separados por 0.05. Si bajas `d` en el programa, la diferencia disminuye hasta donde lo permite el paso de la malla.

</details>

## Para ver todas las cuentas

- Tesis: Secciones 2.9, 2.10, 4.6 y 4.9, y Apéndice E
- [La energía media de configuración, según Cowan](pdf/energia_media_cowan.pdf): Sección 7, con el teorema del virial

---

[Anterior: lección 7](07_sin_funciones_base.md) · [Índice](README.md) · [Siguiente: lección 9](09_resultados.md)
