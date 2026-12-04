# Guion de demostración del ASR (MMS) — 5 minutos

**Qué pide el docente:** demostrar (1) el **dataset limpio** y (2) la **aplicación del mismo en tu modelo de IA**.
**Tu respuesta:** el dataset limpio Common Voice `qxp` → alimenta a **Meta MMS**, que **trae quechua de forma nativa** y transcribe voz quechua a texto **sin que entrenemos nada**.

> **Por qué MMS:** `facebook/mms-1b-all` incluye un adaptador de **quechua sur entrenado por Meta** (`quz`, Cusco-Collao — el dialecto objetivo de la tesis). Esta demo activa ese adaptador y transcribe en CPU, sin entrenar. Es el **componente ASR** del pipeline en cascada de la tesis.

---

## Antes de empezar (una sola vez, con internet)

MMS pesa **~3.9 GB**; **descárgalo ANTES de la clase** (no se descarga en vivo). En tu WSL:

```bash
cd 03_Proyecto_IA
source venv_alumno/bin/activate
# Descarga/cachea MMS (una sola vez):
python3 -c "from transformers import AutoProcessor,Wav2Vec2ForCTC; \
AutoProcessor.from_pretrained('facebook/mms-1b-all'); \
Wav2Vec2ForCTC.from_pretrained('facebook/mms-1b-all')"
python3 preflight_demo_mms.py   # debe decir: TODO LISTO
```

- Si `preflight_demo_mms.py` dice **TODO LISTO** → **Plan A** (demo en vivo).
- Si falla (MMS sin descargar, sin audios…) → **Plan B**: proyecta el notebook de respaldo
  (`../Limpieza_Docente/notebook_analisis.html`) y las diapositivas.

---

## Minuto a minuto

| Tiempo | Qué dices / muestras |
|---|---|
| **0:00–0:30** · Contexto | "Mi tesis es un sistema ASR→traducción→voz para la comunicación médico-paciente en quechua. Hoy muestro la **pieza de entrada** (reconocimiento de voz) y el **dataset limpio** con que se afina — con el modelo **Meta MMS**." |
| **0:30–1:30** · Dataset limpio | Proyecta la **ficha / notebook**. "Parto del corpus **Common Voice 27.0 qxp**: **22 727** clips → **21 653** tras limpieza (−4,7 % *outliers* IQR). Normalicé el texto **preservando la glotalización** `p' t' ch' k' q'` y particioné **por frase** (anti-fuga): 0 fugas." |
| **1:30–2:00** · El puente | "Ese dataset limpio se concreta en `metadata.csv`: pares (audio, texto) del **dominio salud**, `.wav` 16 kHz mono + transcripción normalizada. **Es lo que consume el modelo.**" |
| **2:00–4:00** · Modelo (MMS) | Corre `python3 demo_pipeline_mms.py`. "El modelo es **Meta MMS**: **trae quechua de forma nativa**, activo el adaptador `quz`/`qxp` y transcribo audios reales **sin entrenar**. Aquí la **referencia humana** (REF) y la **predicción de MMS** (PRED)." Señala una fila. |
| **4:00–5:00** · Cierre | "Hoy corre **100 % local en CPU**, solo inferencia: **MMS conoce el quechua**. En la tesis se **afina ese adaptador** (`2_train_mms.py`) sobre el corpus de salud en una GPU robusta para bajar aún más el WER." |

---

## Frases clave (por si te preguntan)

- **"¿Por qué MMS?"** → MMS (`facebook/mms-1b-all`) está entrenado en 1100+ idiomas e
  **incluye quechua sur** de forma nativa; parte de una representación que **ya conoce la
  fonología quechua** → mejor WER, sin entrenar desde cero.
- **"¿`qxp` o `quz`?"** → El audio de la demo es `qxp` (Puno); el objetivo de la tesis es `quz`
  (Cusco). Ambos son **quechua Collao**, muy próximos. La demo usa el mejor adaptador disponible
  en MMS (prefiere `qxp`; si no, `quz`).
- **"¿Entrenaste MMS hoy?"** → No. Hoy muestro el **adaptador nativo** de Meta corriendo en CPU.
  El **entrenamiento/afinado** del adaptador sobre salud es trabajo de la tesis (`2_train_mms.py`,
  pensado para GPU; congela la base de 1B y entrena solo el adaptador).
- **"¿Por qué congelar la base de 1B?"** → Es la estrategia oficial de Meta/HF para MMS: entrenar
  solo el adaptador (pocas capas) es rápido, cabe en una GPU y evita el olvido catastrófico.

---

## Comando de la demo (ténlo a la vista)

```bash
bash demo_en_vivo_mms.sh            # preflight + transcripción con MMS (quechua nativo)
# o por partes:
python3 preflight_demo_mms.py       # checklist (incluye: ¿MMS descargado?)
python3 demo_pipeline_mms.py        # dataset limpio -> puente -> MMS transcribe (3 audios)
N_DEMO=5 python3 demo_pipeline_mms.py
```

> Todo corre en tu **WSL local** (sin nube). `cuda False` = inferencia en CPU de tu laptop.
> La descarga de MMS (~3.9 GB) se hace **una sola vez, antes** de la clase.
