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
LANG_CODE = os.environ.get("LANG_CODE", "quz")  # codigo MMS para convertir el checkpoint
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", "30"))   # Kaggle 12 h: 200 es irreal; 30 es un piso util
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "2e-4"))
MAX_TRAIN_SAMPLES = int(os.environ.get("MAX_TRAIN_SAMPLES", "0"))  # 0 = todos
SAMPLE_TEXT = os.environ.get(
    "SAMPLE_TEXT", "Allillanchu, imaynallan kashanki. Hampiq wasiman hamuni.")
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
    df = df.dropna(subset=["audio", "text"])
    df = df[df["text"].astype(str).str.strip().astype(bool)]
    if MAX_TRAIN_SAMPLES > 0 and len(df) > MAX_TRAIN_SAMPLES:
        df = df.sample(n=MAX_TRAIN_SAMPLES, random_state=42).reset_index(drop=True)
        print(f"  (MAX_TRAIN_SAMPLES) corpus limitado a {len(df)} pares")

    ds = Dataset.from_pandas(df, preserve_index=False)
    ds = ds.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))
    destino = OUTPUT_DIR / "dataset_tts"
    ds.save_to_disk(str(destino))
    print(f"  Dataset TTS preparado: {len(ds)} pares (texto -> audio)  ->  {destino.relative_to(PROJECT_DIR)}/")
    return destino


def preparar_receta():
    """Clona la receta oficial de VITS, compila monotonic_align y crea el checkpoint
    CON discriminador (MMS-TTS en HF solo trae el generador; el afinado es adversarial).

    Devuelve la ruta local del checkpoint entrenable (model_name_or_path para la config).
    """
    # 1) Clonar la receta si falta.
    if not RECIPE_DIR.exists():
        print(f"  Clonando la receta VITS en {RECIPE_DIR.name}/ ...", flush=True)
        subprocess.run(["git", "clone", "--depth", "1", RECIPE_URL, str(RECIPE_DIR)],
                       check=True)

    # 2) Compilar monotonic_align (extension en C que VITS necesita para alinear).
    ma_dir = RECIPE_DIR / "monotonic_align"
    if ma_dir.exists():
        (ma_dir / "monotonic_align").mkdir(parents=True, exist_ok=True)
        print("  Compilando monotonic_align ...", flush=True)
        subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"],
                       cwd=str(ma_dir), check=False)

    # 3) Convertir el checkpoint para anadirle el discriminador.
    ckpt_dir = OUTPUT_DIR / f"mms-tts-{LANG_CODE}-train"
    convert = RECIPE_DIR / "convert_original_discriminator_checkpoint.py"
    if (ckpt_dir / "config.json").exists():
        print(f"  Checkpoint con discriminador ya existe: {ckpt_dir.name}/")
    elif convert.exists():
        print(f"  Creando checkpoint con discriminador para '{LANG_CODE}' ...", flush=True)
        subprocess.run(
            [sys.executable, str(convert),
             "--language_code", LANG_CODE,
             "--pytorch_dump_folder_path", str(ckpt_dir)],
            cwd=str(RECIPE_DIR), check=True)
    else:
        raise FileNotFoundError(
            f"No se hallo {convert.name} en la receta. Revisa el clon de {RECIPE_URL}.")
    return ckpt_dir


def escribir_config(dataset_dir, model_path):
    """Escribe la configuracion JSON para la receta oficial de finetuning de VITS."""
    cfg = {
        "project_name": "tts_quechua_quz",
        "model_name_or_path": str(model_path),
        "overwrite_output_dir": True,
        "output_dir": str(OUTPUT_DIR / "modelo_tts_quechua"),
        "push_to_hub": False,
        "report_to": "none",
        # --- Datos ---
        "dataset_name": str(dataset_dir),
        "audio_column_name": "audio",
        "text_column_name": "text",
        "train_split_name": "train",
        "eval_split_name": "train",
        "speaker_id_column_name": None,
        "override_speaker_embeddings": True,   # corpus multi-hablante sin ids de locutor
        "filter_on_speaker_id": None,
        "max_tokens_length": 500,
        "max_duration_in_seconds": 20.0,
        "min_duration_in_seconds": 1.0,
        "preprocessing_num_workers": 4,
        # --- Entrenamiento ---
        "do_train": True,
        "num_train_epochs": NUM_EPOCHS,
        "gradient_accumulation_steps": 1,
        "gradient_checkpointing": False,
        "per_device_train_batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "adam_beta1": 0.8,
        "adam_beta2": 0.99,
        "warmup_ratio": 0.01,
        "group_by_length": False,
        "fp16": True,
        "seed": 456,
        # --- Evaluacion / muestra generada ---
        "do_eval": True,
        "eval_steps": 50,
        "per_device_eval_batch_size": BATCH_SIZE,
        "max_eval_samples": 25,
        "full_generation_sample_text": SAMPLE_TEXT,
        "logging_steps": 10,
        "save_total_limit": 1,
        # --- Pesos de la perdida ADVERSARIAL (generador + discriminador), propios de VITS ---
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

    # 1) Receta + checkpoint con discriminador (adversarial)
    model_path = preparar_receta()
    # 2) Dataset (reutiliza el original del ASR) + 3) configuracion
    dataset_dir = preparar_dataset()
    config = escribir_config(dataset_dir, model_path)

    # 4) Lanzar la receta oficial de finetuning de VITS (entrenamiento adversarial)
    recipe_script = RECIPE_DIR / "run_vits_finetuning.py"
    if solo_preparar:
        print("\n  (--solo-preparar) Receta, dataset y config listos. No se lanza el entrenamiento.")
    elif recipe_script.exists():
        print(f"\n  Lanzando la receta oficial con accelerate: {recipe_script}")
        r = subprocess.run(["accelerate", "launch", str(recipe_script), str(config)],
                           cwd=str(RECIPE_DIR))
        if r.returncode != 0:
            print("  'accelerate' fallo o no esta; reintentando con python directo ...")
            r = subprocess.run([sys.executable, str(recipe_script), str(config)],
                               cwd=str(RECIPE_DIR))
        sys.exit(r.returncode)
    else:
        raise FileNotFoundError(
            f"No se hallo {recipe_script.name} en la receta clonada ({RECIPE_DIR}).")

    print("=" * 74)


if __name__ == "__main__":
    main()
