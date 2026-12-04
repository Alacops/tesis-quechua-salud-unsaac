"""
preflight_demo_mms.py — Verificacion previa de la demo del ASR (MMS).

Comprueba en segundos, ANTES de exponer, que la demo de MMS puede correr:
dependencias, datos, y lo mas importante -> que el modelo MMS esta DESCARGADO
(cacheado) y que expone un adaptador de quechua. Si MMS no esta en cache, avisa
para descargarlo ANTES de la clase (son ~3.9 GB; no se descarga en vivo).

Uso:
    python3 preflight_demo_mms.py     # 0 si todo OK, 1 si hay un critico
"""

import importlib.util
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

PROJECT_DIR = Path(__file__).resolve().parent
REPO_DIR = PROJECT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_NAME = os.environ.get("MMS_MODEL", "facebook/mms-1b-all")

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


def aviso(cond, ok_msg, warn_msg):
    print((OK if cond else AVISO) + (ok_msg if cond else warn_msg))


print("=" * 74)
print("VERIFICACION PREVIA DE LA DEMO ASR  (dataset limpio -> MMS con quechua nativo)")
print("=" * 74)

# --- 1) Dependencias --- (solo se comprueba que ESTAN instaladas, sin importarlas:
# importar librosa/torch/transformers tarda decenas de segundos y no hace falta aqui)
faltan = [m for m in ("torch", "transformers", "librosa", "pandas")
          if importlib.util.find_spec(m) is None]
critico(
    not faltan,
    "Dependencias presentes: torch, transformers, librosa, pandas",
    f"Faltan dependencias: {', '.join(faltan)}  ->  activa el venv e instala requirements.txt",
)

# --- 2) Modelo MMS descargado (cacheado) y con adaptador de quechua ---
# Se lee vocab.json directamente desde la cache (rapido, sin instanciar el
# procesador, que para MMS tarda demasiado para un "checklist en segundos").
mms_ok = False
lang_detectado = None
adaptador_en_cache = False
if not faltan:
    try:
        from huggingface_hub import try_to_load_from_cache

        cfg = try_to_load_from_cache(MODEL_NAME, "config.json")
        pesos = try_to_load_from_cache(MODEL_NAME, "model.safetensors")
        vocab = try_to_load_from_cache(MODEL_NAME, "vocab.json")
        base_ok = all(isinstance(x, str) and Path(x).exists() for x in (cfg, pesos, vocab))

        if base_ok:
            import json

            with open(vocab, encoding="utf-8") as f:
                adap = set(json.load(f).keys())  # MMS: claves = idiomas/adaptadores
            for cand in ("qxp", "quz", "quy", "qwh", "quh", "qvc"):
                if cand in adap:
                    lang_detectado = cand
                    break
            mms_ok = lang_detectado is not None
            if lang_detectado:
                ad = try_to_load_from_cache(MODEL_NAME, f"adapter.{lang_detectado}.safetensors")
                adaptador_en_cache = isinstance(ad, str) and Path(ad).exists()
    except Exception:
        mms_ok = False

critico(
    mms_ok,
    f"MMS en cache y con adaptador de quechua '{lang_detectado}' (modelo: {MODEL_NAME})",
    f"MMS NO esta listo. Descargalo ANTES de la clase (~3.9 GB):  "
    f"python3 -c \"from transformers import AutoProcessor,Wav2Vec2ForCTC; "
    f"AutoProcessor.from_pretrained('{MODEL_NAME}'); "
    f"Wav2Vec2ForCTC.from_pretrained('{MODEL_NAME}')\"",
)
if mms_ok:
    aviso(
        adaptador_en_cache,
        f"Adaptador 'adapter.{lang_detectado}.safetensors' tambien en cache (demo 100% offline)",
        f"El adaptador '{lang_detectado}' se bajara al correr (pocos MB, necesita internet la 1a vez)",
    )

# --- 3) Puente: data/metadata.csv + audios ---
metas = list(DATA_DIR.rglob("metadata.csv"))
critico(
    bool(metas),
    "Puente presente: data/metadata.csv",
    "No se encontro data/metadata.csv  ->  ejecuta: python3 1_setup_data.py",
)
if metas:
    try:
        import pandas as pd

        meta = metas[0]
        df = pd.read_csv(meta)
        base = meta.parent
        faltantes = [
            r["audio_path"]
            for _, r in df.head(3).iterrows()
            if not (base / r["audio_path"]).resolve().exists()
        ]
        critico(
            not faltantes,
            f"Audios de la demo presentes ({len(df)} pares en total)",
            f"Faltan audios referenciados por metadata.csv: {faltantes}",
        )
    except Exception as e:
        critico(False, "", f"No se pudo leer metadata.csv: {e}")

# --- 4) CSV del dataset limpio/particionado (Parte 1 de la demo) ---
csv_limpio = None
for nombre in ("dataset_particionado.csv", "dataset_limpio_docente.csv"):
    hits = list(REPO_DIR.rglob(nombre))
    if hits:
        csv_limpio = hits[0]
        break
aviso(
    csv_limpio is not None,
    f"Dataset limpio hallado: {csv_limpio.relative_to(REPO_DIR) if csv_limpio else ''}",
    "No se hallo dataset_particionado.csv  ->  la demo usara las cifras del informe (no critico)",
)

print("=" * 74)
if criticos_fallidos == 0:
    print("RESULTADO:  TODO LISTO. La demo del ASR (MMS) puede ejecutarse con seguridad.")
    print("=" * 74)
    sys.exit(0)
else:
    print(f"RESULTADO:  {criticos_fallidos} problema(s) CRITICO(S). Corrige antes de exponer.")
    print("=" * 74)
    sys.exit(1)
