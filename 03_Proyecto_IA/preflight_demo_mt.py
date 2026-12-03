"""
preflight_demo_mt.py — Verificacion previa de la demo del paso 2 (traduccion, NLLB).

Comprueba en segundos, ANTES de exponer, que la demo de traduccion puede correr:
dependencias, datos, y que el modelo NLLB esta DESCARGADO (cacheado) y trae el
codigo de quechua. Si NLLB no esta en cache, avisa para descargarlo ANTES de la
clase (~2.4 GB; no se descarga en vivo).

Uso:
    python3 preflight_demo_mt.py     # 0 si todo OK, 1 si hay un critico
"""

import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_NAME = os.environ.get("MT_MODEL", "facebook/nllb-200-distilled-600M")
QUECHUA = os.environ.get("MT_LANG", "quy_Latn")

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
print("VERIFICACION PREVIA DE LA DEMO (paso 2)  —  traduccion es<->quechua con NLLB")
print("=" * 74)

# --- 1) Dependencias --- (solo se comprueba que ESTAN instaladas, sin importarlas)
faltan = [m for m in ("torch", "transformers", "pandas")
          if importlib.util.find_spec(m) is None]
critico(
    not faltan,
    "Dependencias presentes: torch, transformers, pandas",
    f"Faltan dependencias: {', '.join(faltan)}  ->  activa el venv e instala requirements.txt",
)

# --- 2) Modelo NLLB descargado (cacheado) y con el codigo de quechua ---
# Se leen los ficheros de la cache directamente (rapido, sin importar transformers).
nllb_ok = False
if not faltan:
    try:
        from huggingface_hub import try_to_load_from_cache

        cfg = try_to_load_from_cache(MODEL_NAME, "config.json")
        tokj = try_to_load_from_cache(MODEL_NAME, "tokenizer.json")
        pesos = None
        for nombre in ("model.safetensors", "pytorch_model.bin"):
            hit = try_to_load_from_cache(MODEL_NAME, nombre)
            if isinstance(hit, str) and Path(hit).exists():
                pesos = hit
                break
        base_ok = (isinstance(cfg, str) and Path(cfg).exists()
                   and isinstance(tokj, str) and Path(tokj).exists()
                   and pesos is not None)
        if base_ok:
            # El codigo de idioma (p. ej. quy_Latn) aparece en tokenizer.json.
            with open(tokj, encoding="utf-8") as f:
                nllb_ok = QUECHUA in f.read()
    except Exception:
        nllb_ok = False

critico(
    nllb_ok,
    f"NLLB en cache y con codigo de quechua '{QUECHUA}' (modelo: {MODEL_NAME})",
    f"NLLB NO esta listo. Descargalo ANTES de la clase (~2.4 GB):  "
    f"python3 -c \"from transformers import AutoTokenizer,AutoModelForSeq2SeqLM; "
    f"AutoTokenizer.from_pretrained('{MODEL_NAME}'); "
    f"AutoModelForSeq2SeqLM.from_pretrained('{MODEL_NAME}')\"",
)

# --- 3) Datos: data/metadata.csv (de donde salen las frases quechua a traducir) ---
metas = list(DATA_DIR.rglob("metadata.csv"))
if metas:
    try:
        import pandas as pd

        df = pd.read_csv(metas[0])
        tiene_texto = "text" in df.columns and len(df) > 0
        critico(
            tiene_texto,
            f"Frases quechua disponibles: data/metadata.csv ({len(df)} filas)",
            "data/metadata.csv no tiene columna 'text' o esta vacio",
        )
    except Exception as e:
        critico(False, "", f"No se pudo leer metadata.csv: {e}")
else:
    # No es critico: la demo cae a frases de ejemplo si no hay metadata.csv.
    print(AVISO + "No se hallo data/metadata.csv  ->  la demo usara frases quechua de ejemplo")

print("=" * 74)
if criticos_fallidos == 0:
    print("RESULTADO:  TODO LISTO. La demo de traduccion puede ejecutarse con seguridad.")
    print("=" * 74)
    sys.exit(0)
else:
    print(f"RESULTADO:  {criticos_fallidos} problema(s) CRITICO(S). Corrige antes de exponer.")
    print("=" * 74)
    sys.exit(1)
