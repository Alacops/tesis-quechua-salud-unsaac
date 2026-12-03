# Guion de demostración — Paso 2: Traducción (NLLB) — 5 minutos

**Dónde encaja:** tu tesis es una cadena de 3 piezas → **ASR → Traducción → Voz**. Ya mostraste el **paso 1** (reconocimiento de voz). Hoy muestras el **paso 2**: la **traducción bidireccional español↔quechua**, que es el corazón del título de tu tesis.

**Tu respuesta:** así como MMS ya traía quechua para el habla, **Meta NLLB-200 trae quechua sureño nativo (`quy_Latn`)** para la traducción. Traduce en ambos sentidos **sin que entrenemos nada**, 100 % local en CPU.

> **Cómo se conecta con el paso 1:** son modelos **separados** que se unen al usarlos (cascada). El texto quechua que produce el ASR **entra directo** al traductor. Por eso la demo lee las transcripciones quechua de `metadata.csv` (la salida del ASR) y las traduce — **usa tu dataset original, sin corpus nuevo**.

---

## Antes de empezar (una sola vez, con internet)

NLLB pesa **~2.4 GB**; **descárgalo ANTES de la clase**. En tu WSL:

```bash
cd /mnt/c/Users/User/Desktop/UNSAAC/2026-2/SEMINARIO_2/03_Proyecto_IA
source venv_alumno/bin/activate
python3 -c "from transformers import AutoTokenizer,AutoModelForSeq2SeqLM; \
AutoTokenizer.from_pretrained('facebook/nllb-200-distilled-600M'); \
AutoModelForSeq2SeqLM.from_pretrained('facebook/nllb-200-distilled-600M')"
python3 preflight_demo_mt.py     # debe decir: TODO LISTO
```

---

## Minuto a minuto

| Tiempo | Qué dices / muestras |
|---|---|
| **0:00–0:30** · Dónde estamos | "Mi sistema es ASR → **traducción** → voz. Ya mostré el reconocimiento de voz; hoy la **pieza 2**: traducir español↔quechua. Es lo que vuelve *bidireccional* a mi tesis." |
| **0:30–1:30** · El puente | "El reconocedor convierte la voz del paciente en **texto quechua**. Ese texto **entra al traductor**. Uso transcripciones reales del dataset como entrada — es la salida del paso 1." |
| **1:30–3:30** · Traducción en vivo | Corre `python3 demo_pipeline_mt.py`. "NLLB trae quechua nativo. Traduzco en **dos sentidos**: lo que dice el **paciente** (quechua→español, para que el médico entienda) y lo que dice el **médico** (español→quechua, para el paciente)." Señala un ejemplo de cada sentido. |
| **3:30–5:00** · Cierre honesto | "Funciona de fábrica, pero con límites: NLLB trae quechua de **Ayacucho** (`quy`), y mi objetivo clínico es el **cusqueño** (`quz`). Además falla en palabras del dominio. Por eso la tesis **afina** NLLB (`3_train_mt.py`, en GPU) sobre un **corpus clínico paralelo** español-quechua." |

---

## Capturas reales (de la ejecución en tu laptop, CPU)

**Paciente (quechua) → español**, para que el médico entienda:
```
QUE : Allin kawsaypaq kusikuy ancha allinmi.
ES  : La alegría es una buena parte de la vida.          ✅ acierto

QUE : Pikunawanmi qayna p'unchay chakraykichispi llamk'arqanchis?
ES  : ¿Cuándo hemos trabajado en vuestro campo?          ≈ aproximado

QUE : Mañakuskayqi asnuta apapuy
ES  : Consigue la pena                                    ❌ pierde "asnu" (burro)
```

**Médico (español) → quechua**, para el paciente:
```
ES  : ¿Dónde le duele?            →  QUE : ¿Maypin sasachakun?
ES  : ¿Qué lo trae a la consulta? →  QUE : ¿Imamantataq qhawariykiman pushan?
ES  : ¿Hace cuánto se siente mal? →  QUE : ¿Qawasqarim mana allinchu kanman?
```

> **Usa los aciertos Y los fallos a tu favor:** los aciertos prueban que NLLB entiende quechua; los fallos (`asnu`→"pena", dialecto `quy`≠`quz`) son **exactamente** lo que justifica el afinado de tu tesis. Es honestidad científica, no debilidad.

---

## Frases clave (por si preguntan)

- **"¿La salida del ASR basta para entrenar el traductor?"** → No. El ASR da **solo quechua**; un traductor necesita **pares** español↔quechua alineados. El dataset original es monolingüe. Para *usar* (demo) sí basta; para *entrenar* hace falta un corpus paralelo (gold público, back-translation, o banco clínico validado).
- **"¿Por qué NLLB y no Google Translate?"** → NLLB es **abierto**, reproducible, se puede **afinar** al dominio clínico y al dialecto `quz`, y corre **local** (sin enviar datos del paciente a la nube — clave en salud).
- **"¿Por qué `quy` si tu objetivo es `quz`?"** → NLLB solo trae `quy` (Ayacucho); `quy` y `quz` son **quechua sureño**, muy próximos. La tesis cierra la brecha afinando con corpus cusqueño.

---

## Comandos de la demo (ténlos a la vista)

```bash
bash demo_en_vivo_mt.sh            # preflight + traducción bidireccional
# o por partes:
python3 preflight_demo_mt.py       # checklist (incluye: ¿NLLB descargado?)
python3 demo_pipeline_mt.py        # traduce en ambos sentidos
N_DEMO=4 python3 demo_pipeline_mt.py
```

> Todo corre en tu **WSL local** (sin nube). La descarga de NLLB (~2.4 GB) se hace **una sola vez, antes** de la clase.
