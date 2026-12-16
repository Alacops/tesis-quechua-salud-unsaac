"""
build_asr_metadata.py — Escala el dataset del ASR de 400 a ~17k ejemplos.

El demostrador usaba data/metadata.csv con solo 400 audios, pero tu dataset YA
particionado y limpio (dataset_particionado.csv, del EDA del Cap. IV) tiene ~16.9k
ejemplos etiquetados como 'salud'. Este script genera un data/metadata.csv grande
para el entrenamiento en la nube, apuntando a los clips reales de Common Voice.

Entra:
  - PARTICION_CSV : dataset_particionado.csv (cols: path, sentence_norm,
                    is_healthcare, split_sentence, ...).
  - CLIPS_DIR     : carpeta con los .mp3 de Common Voice (qxp/clips).

Sale:
  - data/metadata.csv  (cols: audio_path, text)  -> lo lee 2_train_mms.py y 4_train_tts.py

Las rutas se escriben ABSOLUTAS (en Linux de la nube, 2_train_mms.py las resuelve
tal cual). El ASR re-muestrea a 16 kHz y lee mp3 con librosa; no hace falta convertir.

Uso (ajusta las rutas a donde montaste los datos en la nube):
  CLIPS_DIR=/kaggle/input/cv-qxp/clips \
  PARTICION_CSV=/kaggle/input/particion/dataset_particionado.csv \
  python3 build_asr_metadata.py

Variables de entorno:
  PARTICION_CSV   ruta del dataset particionado (def. ../ENTREGA_CLASSROOM/.../dataset_particionado.csv)
  CLIPS_DIR       carpeta de .mp3 de Common Voice (def. corpus extraido local)
  SOLO_SALUD      1 = solo is_healthcare==1 (def. 1); 0 = todo el corpus
  SPLIT           'train' (def.), 'all', 'test' o 'val' segun split_sentence
  TEXT_COL        columna de texto (def. sentence_norm; fallback sentence)
  MAX             tope de ejemplos (0 = todos)
  OUT             nombre del CSV de salida (def. metadata.csv; p.ej. metadata_eval.csv)
"""

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

PARTICION_CSV = os.environ.get(
    "PARTICION_CSV",
    str(PROJECT_DIR.parent / "ENTREGA_CLASSROOM" / "Limpieza_Dataset" / "dataset_particionado.csv"),
)
CLIPS_DIR = os.environ.get(
    "CLIPS_DIR",
    str(PROJECT_DIR / "1789492511207-cv-corpus-27.0-2026-09-11-qxp"
        / "cv-corpus-27.0-2026-09-11" / "qxp" / "clips"),
)
SOLO_SALUD = os.environ.get("SOLO_SALUD", "1") == "1"
SPLIT = os.environ.get("SPLIT", "train")
TEXT_COL = os.environ.get("TEXT_COL", "sentence_norm")
MAX = int(os.environ.get("MAX", "0"))


def main():
    import pandas as pd

    csv = Path(PARTICION_CSV)
    clips = Path(CLIPS_DIR)
    if not csv.exists():
        raise FileNotFoundError(f"No se encontro el particionado: {csv}")
    if not clips.is_dir():
        raise FileNotFoundError(
            f"No se encontro la carpeta de clips: {clips}\n"
            "  Ajusta CLIPS_DIR a la carpeta con los .mp3 de Common Voice (qxp/clips)."
        )

    df = pd.read_csv(csv)
    print(f"Particionado: {len(df)} filas")

    if SOLO_SALUD and "is_healthcare" in df.columns:
        df = df[df["is_healthcare"] == 1]
        print(f"  tras filtrar salud: {len(df)}")
    if SPLIT != "all" and "split_sentence" in df.columns:
        df = df[df["split_sentence"] == SPLIT]
        print(f"  tras filtrar split='{SPLIT}': {len(df)}")

    text_col = TEXT_COL if TEXT_COL in df.columns else "sentence"
    if text_col not in df.columns or "path" not in df.columns:
        raise ValueError("El CSV debe tener columnas 'path' y texto ('sentence_norm' o 'sentence').")

    # Construye la ruta absoluta SIN resolve() y verifica con UNA sola lectura del
    # directorio. En el mount de Kaggle (FUSE) hacer resolve()/exists() archivo por
    # archivo sobre ~13k clips tarda MINUTOS; esto lo deja en segundos.
    df = df[["path", text_col]].dropna().rename(columns={text_col: "text"})
    df["audio_path"] = str(clips) + "/" + df["path"].astype(str)
    print(f"  leyendo el listado de {clips} ...", flush=True)
    disponibles = set(os.listdir(clips))
    existe = df["path"].isin(disponibles)
    faltan = int((~existe).sum())
    if faltan:
        print(f"  AVISO: {faltan} clips no estan en la carpeta y se omiten.")
    df = df[existe]

    df = df[df["text"].astype(str).str.strip() != ""]
    if MAX > 0:
        df = df.head(MAX)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    salida = DATA_DIR / os.environ.get("OUT", "metadata.csv")
    df[["audio_path", "text"]].to_csv(salida, index=False)
    print(f"\nListo: {len(df)} ejemplos -> {salida.relative_to(PROJECT_DIR)}")
    print("Ahora puedes entrenar el ASR:  python3 2_train_mms.py")


if __name__ == "__main__":
    main()
