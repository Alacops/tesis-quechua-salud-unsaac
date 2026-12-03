"""
preflight_demo.py — Verificacion previa (preflight) de la demostracion.

Comprueba en segundos, ANTES de exponer, que todo lo que la demo necesita esta
en su sitio. Imprime un checklist claro y sale con codigo != 0 si algo CRITICO
falta, para abortar a tiempo en vez de fallar en vivo.

Uso:
    python3 preflight_demo.py        # devuelve 0 si todo OK, 1 si hay un critico
"""

import importlib
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
REPO_DIR = PROJECT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "outputs" / "modelo_quechua_asr"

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
print("VERIFICACION PREVIA DE LA DEMO  (dataset limpio -> modelo de IA)")
print("=" * 74)

# --- 1) Dependencias de Python ---
faltan = []
for mod in ("torch", "transformers", "librosa", "pandas"):
    try:
        importlib.import_module(mod)
    except Exception:
        faltan.append(mod)
critico(
    not faltan,
    "Dependencias presentes: torch, transformers, librosa, pandas",
    f"Faltan dependencias: {', '.join(faltan)}  ->  activa el venv e instala requirements.txt",
)

# --- 2) Modelo final ya entrenado ---
pesos = MODEL_DIR / "model.safetensors"
critico(
    pesos.exists(),
    f"Modelo entrenado presente: {pesos.relative_to(PROJECT_DIR)}",
    f"No existe el modelo en {MODEL_DIR}  ->  entrena con: python3 2_train.py",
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
        # Comprueba que existan los primeros 3 audios (los que muestra la demo).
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

# --- 5) Respaldo (Plan B) ---
respaldo = list(REPO_DIR.rglob("notebook_analisis.html"))
aviso(
    bool(respaldo),
    f"Respaldo Plan B disponible: {respaldo[0].relative_to(REPO_DIR) if respaldo else ''}",
    "No se hallo notebook_analisis.html (respaldo Plan B)  ->  no critico",
)

print("=" * 74)
if criticos_fallidos == 0:
    print("RESULTADO:  TODO LISTO. La demo puede ejecutarse con seguridad.")
    print("=" * 74)
    sys.exit(0)
else:
    print(f"RESULTADO:  {criticos_fallidos} problema(s) CRITICO(S). Corrige antes de exponer.")
    print("=" * 74)
    sys.exit(1)
