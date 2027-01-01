# 9. Resultados: cuando $2p$ gana a $2s$

[Anterior: lección 8](08_presion_y_entropia.md) · [Índice](README.md)

**Al terminar podrás:**

- leer las energías guardadas en `datos/`;
- explicar por qué se invierten los niveles;
- decir qué deja fuera Hartree-Fock.

## El resultado principal

En el litio libre $1s^22s$ tiene menos energía que $1s^22p$. Al comprimir el átomo el orden se invierte, pero solo **entre dos radios**:

| Barrera | $1s^22p$ es la de menor energía |
|---|---|
| $V_0=1$ | $1.533\lt R_c\lt 2.194$ |
| $V_0=5$ | $0.749\lt R_c\lt 2.788$ |

![Energías de las dos configuraciones](../figuras/fig_1_energia_total_2s_2p.png)

Energías de $1s^22s$ y $1s^22p$ contra el radio de la cavidad (Figura 4.7 de la tesis).

## Por qué se invierte

El orbital $2s$ tiene que ser ortogonal al $1s$, y por eso tiene un nodo. Al encerrarlo debe oscilar en menos espacio, y su energía cinética sube más rápido que la del $2p$, que no tiene nodo radial.

## Por qué regresa el orden normal

En cavidades muy pequeñas al electrón de valencia le conviene salir. Ya afuera ve un ion casi igual al del átomo libre, y el $2s$ vuelve a tener menor energía.

## Qué hay que recordar al leer los números

- **La base tiene error.** Con $V_0=1$ es de hasta 9 mHartree; con $V_0=5$ llega a cerca de 0.1 Hartree en $1s^22s$. Para energías de referencia usamos la malla o los elementos finitos.
- **Falta la correlación.** Hartree-Fock deja fuera unos 45 mHartree en el átomo libre, y eso puede mover los radios de cruce.

## Pruébalo

[`ejemplos/09_inversion.py`](../ejemplos/09_inversion.py)

```bash
python ejemplos/09_inversion.py
```

Debe imprimir:

```text
V0 = 1: 1s^2 2p tiene menor energía para 1.533 < Rc < 2.194
   mayor error de la base: 1s^2 2s 9 mHa (Rc = 4.5), 1s^2 2p 6 mHa (Rc = 4.5)
V0 = 5: 1s^2 2p tiene menor energía para 0.748 < Rc < 2.788
   mayor error de la base: 1s^2 2s 97 mHa (Rc = 2), 1s^2 2p 45 mHa (Rc = 1)
```

## En el código

- [`datos/litio_V0_5.csv`](../datos/litio_V0_5.csv) y [`datos/litio_V0_1.csv`](../datos/litio_V0_1.csv) tienen los resultados con la base, y [`datos/elementos_finitos/`](../datos/elementos_finitos) los que no usan base.
- [`codigo/elementos_finitos/cruces.py`](../codigo/elementos_finitos/cruces.py) calcula los radios de cruce con precisión, y [`codigo/figuras_tesis.py`](../codigo/figuras_tesis.py) dibuja todas las figuras.

## Comprueba que lo entendiste

El ejemplo da 0.748 y la tabla 0.749. ¿Cuál es el bueno?

<details><summary>Respuesta</summary>

0.749, que sale de resolver las ecuaciones justo en el cruce. El ejemplo interpola con una recta entre los radios guardados.

</details>

Si solo tuviéramos la base de cinco STO, ¿serían confiables los cruces con $V_0=5$?

<details><summary>Respuesta</summary>

No mucho. El error es distinto en cada configuración, hasta 97 mHartree en $1s^22s$ y 45 en $1s^22p$, y eso mueve el cruce. Por eso se calculan sin base.

</details>

## Para ver todas las cuentas

- Tesis: Capítulo 4

---

[Anterior: lección 8](08_presion_y_entropia.md) · [Índice](README.md)
