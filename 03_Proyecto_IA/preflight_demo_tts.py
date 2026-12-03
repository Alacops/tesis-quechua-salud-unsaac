"""
preflight_demo_tts.py — Verificacion previa de la demo del paso 3 (voz, MMS-TTS).

Comprueba en segundos, ANTES de exponer, que la demo de sintesis puede correr:
dependencias (incluye soundfile para escribir .wav) y que el modelo MMS-TTS esta
DESCARGADO (cacheado). Si no, avisa para descargarlo ANTES de la clase.

Uso:
    python3 preflight_demo_tts.py     # 0 si todo OK, 1 si hay un critico
"""

import importlib.util
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_NAME = os.environ.get("TTS_MODEL", "facebook/mms-tts-quz")

OK = "  [OK]  "
MAL = "  [X]   "
AVISO = "  [!]   "

criticos_fallidos = 0


def critico(cond, ok_msg, fail_msg):
    global criticos_fallidos
    if cond:
        print(OK + ok_msg)
    else:
        print(MAL + fail_msg)
        criticos_fallidos += 1


print("=" * 74)
print("VERIFICACION PREVIA DE LA DEMO (paso 3)  —  sintesis de voz quechua (MMS-TTS)")
print("=" * 74)

# --- 1) Dependencias --- (sin importarlas; soundfile es clave para escribir .wav)
faltan = [m for m in ("torch", "transformers", "soundfile", "pandas")
          if importlib.util.find_spec(m) is None]
critico(
    not faltan,
    "Dependencias presentes: torch, transformers, soundfile, pandas",
    f"Faltan dependencias: {', '.join(faltan)}  ->  activa el venv e instala requirements.txt",
)

# --- 2) Modelo MMS-TTS descargado (cacheado) ---
tts_ok = False
if not faltan:
    try:
        from huggingface_hub import try_to_load_from_cache

        cfg = try_to_load_from_cache(MODEL_NAME, "config.json")
        pesos = None
        for nombre in ("model.safetensors", "pytorch_model.bin"):
            hit = try_to_load_from_cache(MODEL_NAME, nombre)
            if isinstance(hit, str) and Path(hit).exists():
                pesos = hit
                break
        tts_ok = isinstance(cfg, str) and Path(cfg).exists() and pesos is not None
    except Exception:
        tts_ok = False

dialecto = "quz = Cusco-Collao (dialecto de la tesis)" if MODEL_NAME.endswith("quz") else "quechua sur"
critico(
    tts_ok,
    f"MMS-TTS en cache ({MODEL_NAME}, {dialecto})",
    f"MMS-TTS NO esta listo. Descargalo ANTES de la clase:  "
    f"python3 -c \"from transformers import AutoTokenizer,VitsModel; "
    f"AutoTokenizer.from_pretrained('{MODEL_NAME}'); "
    f"VitsModel.from_pretrained('{MODEL_NAME}')\"",
)

# --- 3) Datos: data/metadata.csv (de donde salen los textos quechua a sintetizar) ---
metas = list(DATA_DIR.rglob("metadata.csv"))
if metas:
    try:
        import pandas as pd

        df = pd.read_csv(metas[0])
        critico(
            "text" in df.columns and len(df) > 0,
            f"Textos quechua disponibles: data/metadata.csv ({len(df)} filas)",
            "data/metadata.csv no tiene columna 'text' o esta vacio",
        )
    except Exception as e:
        critico(False, "", f"No se pudo leer metadata.csv: {e}")
else:
    print(AVISO + "No se hallo data/metadata.csv  ->  la demo usara frases quechua de ejemplo")

print("=" * 74)
if criticos_fallidos == 0:
    print("RESULTADO:  TODO LISTO. La demo de sintesis de voz puede ejecutarse con seguridad.")
    print("=" * 74)
    sys.exit(0)
else:
    print(f"RESULTADO:  {criticos_fallidos} problema(s) CRITICO(S). Corrige antes de exponer.")
    print("=" * 74)
    sys.exit(1)
