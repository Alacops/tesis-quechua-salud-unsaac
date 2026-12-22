# Evidencias — Evaluación del ASR con modelo de lenguaje KenLM

**Fecha del experimento:** 2026-12-21
**Entorno:** Kaggle (GPU T4 ×2, Python 3.13), notebook `notebook1ac6171cf5`
**Modelo ASR evaluado:** adaptador de idioma MMS (`modelo_quechua_mms`), salida del
notebook de entrenamiento `notebook673c22ef48`.
**Script:** [`evaluar_asr_lm.py`](../evaluar_asr_lm.py) · **Notebook:** [`evaluar_lm.ipynb`](../evaluar_lm.ipynb)

## Resultado

La decodificación del ASR con un modelo de lenguaje *n*-grama (KenLM, 4-gramas,
corpus de 122 669 frases = transcripciones de *train* qxp + texto quechua de
AmericasNLP quy) **NO mejora el WER** en ninguna configuración. El punto de operación
del reconocedor es, por tanto, la **decodificación voraz**.

Causa raíz: incompatibilidad del decodificador por haz (`pyctcdecode`) con el alfabeto
del MMS (*tokens* de más de un carácter y marcadores especiales); incluso con peso nulo
del LM (α = 0) el WER ya se degrada, de modo que la limitación es **instrumental**, no
lingüística.

Este hallazgo está integrado en la tesis: Cap. IV (Tabla `tab:res-lm`), Discusión
(«Modelo de lenguaje *n*-grama: un resultado negativo informativo») y Conclusiones.

## Capturas

### 1. `2026-12-21_WER_voraz_vs_LM_test_completo.png`
Evaluación sobre el **test completo** (1 627 ejemplos):

| Métrica | Valor |
|---|---|
| WER voraz (greedy) | **21,74 %** |
| WER con LM (α = 0,5, β = 1,5, beam = 100) | 26,86 % |
| Mejora | **−5,12 puntos** (empeora) |

### 2. `2026-12-21_grid_search_alpha_beta.png`
**Barrido α × β** sobre un subconjunto de 300 clips, reutilizando los logits:

- WER voraz (subconjunto) = **26,63 %**
- Mejor punto del LM: α = 0,2, β = 0,0 → **28,35 %** (−1,72; sigue empeorando)
- **Ninguna** combinación baja del voraz → el *n*-grama no aporta.

### 3. `notebook1ac6171cf5.ipynb`
**Corrida completa archivada** (Kaggle Version #2, runtime 52 m 05 s, GPU T4 ×2),
con **todas las celdas y sus salidas incrustadas**: instalación de KenLM, construcción
del corpus y del *n*-grama, y la evaluación con los resultados de arriba. Es el registro
íntegro y reproducible del experimento.

## Reproducibilidad

El experimento se regenera ejecutando `evaluar_lm.ipynb` en Kaggle (adjuntando el
dataset `cv-qxp-salud` y la salida del notebook de entrenamiento del ASR). El modo de
barrido se activa con las variables de entorno `GRID_ALPHAS` / `GRID_BETAS` / `GRID_N`
en `evaluar_asr_lm.py`.
