# Datos: bases, términos y configuraciones excitadas (He a Ne)

Unidades atómicas (Ha, a0); la presión en GPa. Los programas están en `codigo/atomos/`.

| Archivo | Contenido | Programa |
|---|---|---|
| `bases_convergencia.csv` | Error de cinco bases STO respecto al límite HF | `estudio_bases.py` |
| `terminos.csv` | Energía de cada término y configuración en 47 radios, `V0` = 1 y 5 | `barrido_terminos.py barrido` |
| `cruces.csv` | Radios donde cambia el estado base, HF | `barrido_terminos.py cruces` |
| `cruces_mc.csv` | Los mismos con la mezcla 2s²–2p² | `correlacion_valencia.py cruces` |
| `cruces_ci.csv` | Los mismos con todos los electrones correlacionados | Li: `ci_valencia.py`. Be, B, C: `radios_ci.py` (orbitales naturales de `ci_naturales.py`, l ≤ 3). N, O, F: `radios_cc.py` (CCSD(T) de `cc_abierta.py`) |
| `ci_estado_base.csv` | Intervalos de cada estado base con CI | `tablas_articulo_en.py` |
| `brechas_libre.csv`, `brechas_pared.csv` | Excitaciones del átomo libre frente a NIST, y separación de los dos estados más bajos donde no hay cambio (Be, B, C con `V0` = 1; O, F con `V0` = 5) | `brechas_ci.py free`, `brechas_ci.py wall` |
| `relatividad.csv` | Desplazamiento relativista a primer orden (masa-velocidad y Darwin) de los radios | `relatividad.py` |
| `comparacion_rodriguez.csv` | Energías publicadas por Rodríguez-Bautista *et al.* (2015, 2018) y las nuestras con su hamiltoniano | `comparar_rodriguez.py` |
| `comparacion_rodriguez_dura.csv` | Lo mismo para N con pared impenetrable y Ne en `Rc` = 0.7 | `comparar_rodriguez_dura.py` |
| `pared_dura_C.csv`, `pared_dura_cruces.csv` | Pared impenetrable | `pared_dura.py` |

`verificar_barrido.py` revisa `terminos.csv` con el teorema de Hellmann-Feynman. Las tablas y figuras salen de
`tablas_articulo_en.py` y `figuras_articulo_en.py`. Los programas de correlación necesitan `pip install pyscf`.
