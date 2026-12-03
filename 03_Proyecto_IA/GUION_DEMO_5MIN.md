# Guion de demostración — 5 minutos

**Qué pide el docente:** demostrar (1) el **dataset limpio** y (2) la **aplicación del mismo en tu modelo de IA**.
**Tu respuesta:** el dataset limpio Common Voice `qxp` → alimenta un **Whisper-tiny afinado** que transcribe voz quechua a texto.

---

## Antes de empezar (1 minuto, en privado)

Deja **probada y lista** la demo en vivo. En tu WSL:

```bash
cd 03_Proyecto_IA
source venv_alumno/bin/activate       # o venv/bin/activate
python3 preflight_demo.py            # 1º: checklist (modelo, datos, deps) en segundos
python3 demo_pipeline.py             # 2º: debe correr de principio a fin
```

- Si `preflight_demo.py` dice **TODO LISTO** y la demo corre → **Plan A** (demo en vivo).
- Si falla (sin audios, sin torch, etc.) → **Plan B**: proyecta el notebook de respaldo
  (`../Limpieza_Docente/notebook_analisis.html`).
- Ten abiertos de respaldo: la **ficha del dataset** y `outputs/metricas.json`.

> El preflight y `demo_en_vivo.sh` están **blindados**: si el mini-entrenamiento en
> vivo (Parte 1) fallara, la **transcripción** (Parte 2, lo que el docente pide) se
> ejecuta igual con el modelo ya entrenado. También puedes forzar saltarte el
> entrenamiento con `SKIP_TRAIN=1 bash demo_en_vivo.sh`.

---

## Minuto a minuto

| Tiempo | Qué dices / muestras |
|---|---|
| **0:00–0:30** · Contexto | "Mi tesis es un sistema ASR→traducción→voz para la comunicación médico-paciente en quechua. Hoy muestro la **pieza de entrada**: el reconocimiento de voz, y el **dataset limpio** con que se entrena." |
| **0:30–1:30** · Dataset limpio | Proyecta la **ficha / notebook**. Di: "Parto del corpus **Common Voice 27.0 qxp**: **22 727** clips. Tras el protocolo de limpieza quedan **21 653** (−4,7 % por *outliers* IQR). Imputé demografía como `unknown`, eliminé 4 columnas vacías/redundantes, hice **control de calidad acústico** (SNR, silencios) y **normalicé el texto preservando la glotalización** `p' t' ch' k' q'`. Particioné **por frase** (anti-fuga): ninguna frase está en dos particiones." |
| **1:30–2:00** · El puente | "Ese dataset limpio se concreta en `metadata.csv`: **400 pares (audio, texto)** del **dominio salud**, en `.wav` 16 kHz mono + transcripción normalizada. **Esto es exactamente lo que consume el modelo.**" |
| **2:00–4:00** · Modelo (demo) | Corre `python3 demo_pipeline.py`. Mientras aparece: "El modelo es **Whisper-tiny afinado** sobre esas transcripciones. Carga el modelo **ya entrenado** y transcribe audios del dataset: aquí la **referencia humana** (REF) y la **predicción del modelo** (PRED)." Señala una fila REF/PRED. |
| **4:00–5:00** · Cierre honesto | "Es un **demostrador del pipeline completo**, acotado a **5 GB de VRAM** (`metricas.json`). El WER es alto porque son pocos pasos y pocos datos: la **tesis** lo reduce con más datos de salud, más pasos y un modelo mayor. Lo demostrado: el dataset limpio **funciona de extremo a extremo** dentro del modelo de IA." |

---

## Frases clave (por si te preguntan)

- **"¿Por qué español como idioma base?"** → Whisper no trae quechua; se usa el token de
  español (comparte ortografía con el quechua sureño) y se afina sobre quechua. Es el
  proxy estándar para lenguas de bajos recursos.
- **"¿Por qué partición por frase?"** → Cada frase se graba por muchos hablantes; si no se
  separa, el modelo "memoriza" el repertorio y el resultado se infla (fuga de datos).
- **"¿Por qué conservar `p'`, `q'`?"** → Son fonemas (glotalización); borrarlos cambiaría
  la palabra. Por eso la normalización los preserva.
- **"¿El WER alto no es un problema?"** → Es un demostrador con tope de 5 GB y pocos pasos;
  el objetivo de HOY es mostrar la cadena dataset→modelo funcionando, no el sistema final.

---

## Comando de la demo (ténlo a la vista)

**Opción A — todo de corrido (recomendado):** una sola línea hace la secuencia completa
(entrena unos pasos en vivo → transcribe). El mini-entrenamiento va a `outputs_demo/`,
así que **no toca tu modelo final** de `outputs/`.

```bash
bash demo_en_vivo.sh
```

**Opción B — por partes (más control):**

```bash
python3 2_train.py                # entrena (muestra que corre local); Ctrl+C tras unos pasos
python3 demo_pipeline.py          # transcribe con el modelo final (3 audios)
N_DEMO=5 python3 demo_pipeline.py # 5 audios, si sobra tiempo
```

> Todo corre en tu **WSL local** (sin nube). Si el jurado lo pregunta: `cuda False` =
> entrena en CPU de tu laptop; por eso se usa un modelo pequeño y pocos pasos.
