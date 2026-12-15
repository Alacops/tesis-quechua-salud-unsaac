"""
4_train_tts.py — Fine-tuning del SINTETIZADOR de voz quechua con MMS-TTS (paso 3).

Pieza [3] y ULTIMA del pipeline (ASR -> MT -> TTS). Es la version "robusta" del
sintetizador, pensada para GPU: AFINA el modelo **MMS-TTS** de Meta (arquitectura
VITS) sobre audio quechua para acercar la VOZ al hablante/dominio de la tesis.

Punto clave (y bonito): el TTS se entrena con pares (texto -> audio), que es
EXACTAMENTE lo que ya tienes en ./data/metadata.csv (el MISMO dataset del ASR).
A diferencia del traductor, NO necesitas un corpus nuevo: reutilizas el original.

Diferencia tecnica importante respecto a 2_train_mms.py (ASR) y 3_train_mt.py (MT):
  - ASR y MT se afinan con el Trainer estandar de Hugging Face (perdida simple).
  - TTS (VITS) se afina de forma **ADVERSARIAL** (un generador + un discriminador,
    como una GAN) para que la voz suene natural. Eso NO lo cubre el Trainer basico;
    se usa la **receta oficial** de finetuning de VITS/MMS-TTS.

Por eso este script ORQUESTA ese flujo: (1) prepara tu dataset en el formato que
la receta espera, (2) escribe la configuracion, (3) lanza el entrenamiento oficial.

Relacion con la demo:
  - demo_pipeline_tts.py  = version SIMPLE (inferencia, CPU, sin entrenar) para clase.
  - 4_train_tts.py (este) = version ROBUSTA (afina en GPU) para el resultado de tesis.

Uso (en la maquina con GPU):
    python3 4_train_tts.py            # prepara dataset + config y lanza el afinado
    python3 4_train_tts.py --solo-preparar   # solo deja dataset y config listos

Variables de entorno opcionales:
    MODEL_NAME     modelo base MMS-TTS   (def. facebook/mms-tts-quz, Cusco=tesis)
    OUTPUT_DIR     carpeta de salida     (def. outputs_tts_train)
    NUM_EPOCHS     epocas                (def. 200; VITS necesita muchas)
    BATCH_SIZE     lote por dispositivo  (def. 16)
    LEARNING_RATE  tasa de aprendizaje   (def. 2e-4)
    RECIPE_DIR     ruta a finetune-hf-vits si ya lo clonaste (def. ./finetune-hf-vits)
"""

import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / os.environ.get("OUTPUT_DIR", "outputs_tts_train")

MODEL_NAME = os.environ.get("MODEL_NAME", "facebook/mms-tts-quz")
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", "200"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "2e-4"))
RECIPE_DIR = Path(os.environ.get("RECIPE_DIR", str(PROJECT_DIR / "finetune-hf-vits")))
RECIPE_URL = "https://github.com/ylacombe/finetune-hf-vits"

SAMPLING_RATE = 16000


def preparar_dataset():
    """Construye un HF dataset (audio + texto) desde metadata.csv y lo guarda a disco.

    Reutiliza el MISMO dataset del ASR: data/metadata.csv (audio_path, text) en
    quechua. No hace falta ningun corpus nuevo.
    """
    import pandas as pd
    from datasets import Audio, Dataset

    metas = list(DATA_DIR.rglob("metadata.csv"))
    if not metas:
        raise FileNotFoundError(
            "No se encontro ./data/metadata.csv. Ejecuta primero: python3 1_setup_data.py"
        )
    meta = metas[0]
    base = meta.parent
    df = pd.read_csv(meta)
    # Sin resolve() (ver 2_train_mms.py): rutas absolutas se usan tal cual.
    df["audio"] = df["audio_path"].apply(lambda p: p if os.path.isabs(p) else str(base / p))
    df = df[["audio", "text"]].rename(columns={"text": "text"})

    ds = Dataset.from_pandas(df, preserve_index=False)
    ds = ds.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))
    destino = OUTPUT_DIR / "dataset_tts"
    ds.save_to_disk(str(destino))
    print(f"  Dataset TTS preparado: {len(ds)} pares (texto -> audio)  ->  {destino.relative_to(PROJECT_DIR)}/")
    return destino


def escribir_config(dataset_dir):
    """Escribe la configuracion JSON para la receta oficial de finetuning de VITS."""
    cfg = {
        "project_name": "tts_quechua_quz",
        "model_name_or_path": MODEL_NAME,
        "output_dir": str(OUTPUT_DIR / "modelo_tts_quechua"),
        "dataset_name": str(dataset_dir),
        "audio_column_name": "audio",
        "text_column_name": "text",
        "train_split_name": "train",
        "do_train": True,
        "num_train_epochs": NUM_EPOCHS,
        "per_device_train_batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "warmup_ratio": 0.01,
        "fp16": True,
        "preprocessing_num_workers": 4,
        # Pesos de la perdida ADVERSARIAL (generador + discriminador), propios de VITS:
        "weight_disc": 3.0,
        "weight_fmaps": 1.0,
        "weight_gen": 1.0,
        "weight_kl": 1.5,
        "weight_duration": 1.0,
        "weight_mel": 35.0,
        "do_step_schedule_per_epoch": True,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ruta = OUTPUT_DIR / "config_tts.json"
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print(f"  Config de entrenamiento escrita: {ruta.relative_to(PROJECT_DIR)}")
    return ruta


def main():
    import torch

    solo_preparar = "--solo-preparar" in sys.argv

    print("=" * 74)
    print("AFINADO DEL SINTETIZADOR DE VOZ QUECHUA  (MMS-TTS / VITS, paso 3)")
    print("=" * 74)
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        print(f"GPU detectada: {gpu}")
    else:
        print("Sin GPU: el afinado de VITS es MUY pesado en CPU. Este script es para GPU.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Dataset (reutiliza el original del ASR) + 2) configuracion
    dataset_dir = preparar_dataset()
    config = escribir_config(dataset_dir)

    # 3) Lanzar la receta oficial de finetuning de VITS (entrenamiento adversarial)
    recipe_script = RECIPE_DIR / "run_vits_finetuning.py"
    if solo_preparar:
        print("\n  (--solo-preparar) Dataset y config listos. No se lanza el entrenamiento.")
    elif recipe_script.exists():
        print(f"\n  Lanzando la receta oficial: {recipe_script}")
        subprocess.run([sys.executable, str(recipe_script), str(config)], check=False)
    else:
        print("\n  La receta oficial de finetuning de VITS no esta presente. Clonala una vez:")
        print(f"      git clone {RECIPE_URL} {RECIPE_DIR.name}")
        print(f"      pip install -r {RECIPE_DIR.name}/requirements.txt")
        print("      # (incluye un paso para crear el checkpoint con discriminador)")
        print(f"  Y vuelve a ejecutar:  python3 {Path(__file__).name}")
        print(f"\n  Todo lo preparable ya esta listo en: {OUTPUT_DIR.relative_to(PROJECT_DIR)}/")
        print("  (dataset_tts/  +  config_tts.json)")

    print("=" * 74)


if __name__ == "__main__":
    main()
