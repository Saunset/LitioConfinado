# Teoría paso a paso

Nueve lecciones cortas que van del hamiltoniano a los resultados de la tesis. Cada una tiene una idea, sus ecuaciones, un ejemplo en Python, el lugar donde está en el código y preguntas con respuesta.

**Qué conviene saber antes:** el átomo de hidrógeno, espín, álgebra lineal con valores propios, y un poco de Python.

| | Lección | Pregunta que contesta | Ejemplo |
|---|---|---|---|
| 1 | [El problema](01_el_problema.md) | ¿Qué es un átomo confinado? | [`01_un_electron.py`](../ejemplos/01_un_electron.py) |
| 2 | [El determinante](02_el_determinante.md) | ¿Cómo sale la energía de tres electrones? | [`02_determinante.py`](../ejemplos/02_determinante.py) |
| 3 | [La energía media](03_energia_media.md) | ¿De dónde sale el $1/3$ de $1s^22p$? | [`03_factor_un_tercio.py`](../ejemplos/03_factor_un_tercio.py) |
| 4 | [La base y las integrales](04_base_e_integrales.md) | ¿Cómo se convierte en números? | [`04_integrales.py`](../ejemplos/04_integrales.py) |
| 5 | [La condición de mínimo](05_condicion_de_minimo.md) | ¿Cómo se encuentran los orbitales? | [`05_guest_saunders.py`](../ejemplos/05_guest_saunders.py) |
| 6 | [Los exponentes](06_los_exponentes.md) | ¿Cómo se adapta la base a la cavidad? | [`06_exponentes.py`](../ejemplos/06_exponentes.py) |
| 7 | [Sin funciones base](07_sin_funciones_base.md) | ¿Cuánto error deja la base? | [`07_sin_base.py`](../ejemplos/07_sin_base.py) |
| 8 | [Presión y entropía](08_presion_y_entropia.md) | ¿Qué le pasa al átomo al comprimirlo? | [`08_presion_y_entropia.py`](../ejemplos/08_presion_y_entropia.py) |
| 9 | [Resultados](09_resultados.md) | ¿Cuándo gana $2p$ a $2s$? | [`09_inversion.py`](../ejemplos/09_inversion.py) |

Si un símbolo no te suena, está en el [glosario](glosario.md).

## Cómo usarlas

1. Lee la lección y corre el ejemplo. Cambia $R_c$ o $V_0$ y trata de adivinar el resultado antes de verlo.
2. Contesta las preguntas sin abrir la respuesta.
3. Abre en el código la función que se menciona y busca la ecuación.
4. Si quieres todas las cuentas, sigue el PDF que está al final de cada lección.

Para comprobar que todos los ejemplos funcionan en tu computadora: `python ejemplos/probar.py`.

## Notas completas en PDF

De la más corta a la más general:

| Notas | Para qué sirven | Lecciones |
|---|---|---|
| [La energía media del litio](pdf/energia_media_litio.pdf) | Una primera deducción, solo para este átomo | 2, 3 |
| [Del determinante a las ecuaciones que se minimizan](pdf/del_determinante_a_las_ecuaciones.pdf) | El álgebra sin saltar pasos, hasta lo que minimiza cada programa | 2 a 7 |
| [La malla y la base de STO](pdf/malla_y_sto.pdf) | Comparar los dos métodos | 4 a 7 |
| [Momento angular y teorema de Wigner-Eckart](pdf/momento_angular_wigner_eckart.pdf) | Entender los símbolos 3-j | 3 |
| [La energía media según Cowan](pdf/energia_media_cowan.pdf) | El caso general, para cualquier átomo | 2, 3, 5, 8 |

