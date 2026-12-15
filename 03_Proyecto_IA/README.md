# Proyecto IA — Traducción de voz quechua↔español en cascada (ASR → MT → TTS)

## ¿Qué hace el sistema?

Encadena **tres modelos multilingües de código abierto** para traducir **voz a voz**
entre quechua y español, orientado a la comunicación médico–paciente:

```
AUDIO quechua (paciente)
   →  [1] ASR  (MMS)       →  texto quechua
   →  [2] MT   (NLLB)      →  texto español
   →  [3] TTS  (MMS-TTS)   →  AUDIO español (para el médico)
```

Todo se ejecuta **100 % en local y sobre CPU** (sin envío de datos a la nube,
requisito ético en el dominio clínico), al alcance de un equipo modesto. Los tres
modelos **ya incorporan el quechua sureño** de forma nativa, por lo que el
demostrador funciona **sin entrenar nada**: es la línea base sobre la que la tesis
aplica el *fine-tuning*.

## La demostración: `demo_cascada.py`

Es la **demo principal** del proyecto. Ejecuta la cadena completa de extremo a
extremo en una sola corrida (sentido paciente → médico): se **oye** la entrada en
quechua y la salida en español.

```bash
cd 03_Proyecto_IA
source venv_alumno/bin/activate

python3 demo_cascada.py --reproducir          # cascada + oír entrada y salida
N_DEMO=3 python3 demo_cascada.py              # procesa 3 audios (genera los .wav)
AUDIO_IDX=5 python3 demo_cascada.py --reproducir   # empezar en otro audio del dataset
```

Por defecto la demo usa **frases del dominio clínico** (`data/demo_salud.csv`: triaje,
síntomas e indicaciones — p. ej. *"Ipayqa uma nanaywanmi unqushan"*, 'su tía está enferma
con dolor de cabeza'). Para otro conjunto se pasa `META_CSV=<ruta.csv>`.

El script carga cada modelo, lo usa y lo **libera** antes del siguiente para cuidar
la RAM de una laptop. Los audios de salida en español se guardan en `./outputs_tts/`.
El guion de exposición está en [`GUION_DEMO_CASCADA_5MIN.md`](GUION_DEMO_CASCADA_5MIN.md).

### Modelos base (Meta, acceso abierto)

| Componente | Modelo base | Quechua | Función |
|---|---|---|---|
| **ASR** | `facebook/mms-1b-all` | `quz` (Cusco-Collao) | voz quechua → texto |
| **MT**  | `facebook/nllb-200-distilled-600M` | `quy` (Ayacucho) | texto quechua ↔ español |
| **TTS** | `facebook/mms-tts-spa` / `-quz` | `quz` | texto → voz |

## Demos por componente (complementarias)

Para inspeccionar cada etapa por separado:

| Script | Etapa | Qué muestra |
|---|---|---|
| `demo_pipeline_mms.py` | ASR | transcribe audios reales con MMS y mide WER |
| `demo_pipeline_mt.py`  | MT  | traduce quechua ↔ español con NLLB |
| `demo_pipeline_tts.py` | TTS | sintetiza voz a partir de texto con MMS-TTS |

Cada una tiene su guion (`GUION_DEMO_*_5MIN.md`) y su verificación previa
(`preflight_demo_*.py`).

## El camino de la tesis: *fine-tuning* por componente

El demostrador usa los modelos **nativos sin afinar**; de ahí provienen sus errores
(dialecto `quy`≠`quz`, léxico clínico, registro peninsular) que **se propagan** por la
cascada. La tesis los reduce afinando cada pieza sobre datos del dominio:

| Script | Afina | Salida |
|---|---|---|
| `2_train_mms.py` | ASR (adaptador `quz` de MMS) | `./outputs_mms/` |
| `3_train_mt.py`  | MT (NLLB `quy`→`quz` clínico) | `./outputs_mt/` |
| `4_train_tts.py` | TTS (voz `quz`) | `./outputs_tts_train/` |

> **Requiere GPU robusta.** El *fine-tuning* no cabe en el equipo local (WSL2 sin GPU
> dedicada), que se reserva para la **inferencia** del demostrador. El entrenamiento
> se realiza en **GPU en la nube** (Colab Pro, Kaggle o nube institucional) con
> técnicas de bajo consumo de memoria (LoRA/PEFT). Mientras esa etapa esté pendiente,
> los resultados mostrados corresponden a la **línea base nativa** en CPU.

### Entrenamiento en la nube (Kaggle / Colab)

Todo el flujo está en el notebook [`entrenamiento_nube.ipynb`](entrenamiento_nube.ipynb)
(Kaggle recomendado: 30 h/semana de GPU). Pasos y utilidades nuevas:

| Archivo | Función |
|---|---|
| `requirements_cloud.txt` | Dependencias que **no reinstalan torch** (usan el CUDA preinstalado) |
| `build_asr_metadata.py` | Escala `data/metadata.csv` de 400 → ~17k ejemplos de salud |
| `build_parallel.py` | Genera `data/parallel_es_qu.csv` (AmericasNLP quy-spa + clínico propio) |
| `entrenamiento_nube.ipynb` | Orquesta las 3 fases con la precisión (bf16/fp16) autodetectada |

Los corpus públicos usados (citables): **AmericasNLP 2021** (quy-spa, base del traductor)
y **FLORES+** `quy_Latn` (benchmark de BLEU, opcional con `--flores`). El corpus clínico
`quz` propio (`data/clinico_es_qu.csv`) es el aporte de la tesis y se fusiona con prioridad
de dominio.

## Datos

Subconjunto `validated` de **Mozilla Common Voice 27.0**, variedad quechua sureño
`qxp` (Puno, variante Collao, hermana del cusqueño), filtrado al dominio **salud**.
Audio `.wav` 16 kHz mono + `metadata.csv` (`audio_path,text`). Las transcripciones
están **normalizadas** (Unicode NFC, minúsculas, puntuación no pronunciada eliminada)
y **preservan la glotalización** fonémica del quechua (`p'`, `t'`, `ch'`, `k'`, `q'`).
La preparación (limpieza de *outliers* por IQR y **partición anti-fuga** por frase)
es coherente con el Cap. IV de la tesis. El dataset se obtiene con
`python3 1_setup_data.py` (no se incluye en el `.zip`).

## Estructura de la entrega

```
demo_cascada.py        # DEMO PRINCIPAL: pipeline completo ASR → MT → TTS
demo_pipeline_mms.py   # demo del ASR (MMS)
demo_pipeline_mt.py    # demo de la traducción (NLLB)
demo_pipeline_tts.py   # demo de la síntesis (MMS-TTS)
2_train_mms.py         # fine-tuning del ASR (requiere GPU)
3_train_mt.py          # fine-tuning de la traducción (requiere GPU)
4_train_tts.py         # fine-tuning de la síntesis (requiere GPU)
1_setup_data.py        # descarga y prepara el dataset en ./data/
es_peru.py             # normaliza el español peninsular de NLLB al del Perú
requirements.txt       # dependencias con versiones exactas
```

## Instalación

```bash
python3 -m venv venv_alumno
source venv_alumno/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

python3 1_setup_data.py      # crea ./data/ con el dataset
python3 demo_cascada.py      # ejecuta la cascada completa
```
