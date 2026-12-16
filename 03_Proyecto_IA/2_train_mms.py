"""
2_train_mms.py — Fine-tuning de ASR quechua con Meta MMS.

Afina el reconocedor de voz del pipeline usando el modelo multilingue **MMS** de
Meta, que SI incluye el quechua de forma nativa. Esta pensado para una maquina con
GPU ROBUSTA (sin tope artificial de memoria).

Por que MMS para la tesis:
  - MMS (facebook/mms-1b-all) esta entrenado en 1100+ idiomas e incluye variantes
    de quechua sur (p. ej. 'quz' Cusco-Collao, hermana de 'qxp' Puno). Partimos de
    una representacion que YA conoce la fonologia quechua -> mejor WER.

Estrategia (recomendacion oficial de Meta/HF para MMS):
  - Se CONGELA la base de 1B parametros y se entrena SOLO el "adaptador" del idioma
    objetivo (unas pocas capas). Es rapido, cabe de sobra en una GPU robusta y evita
    el olvido catastrofico de la base multilingue.
  - El vocabulario (tokenizer CTC) se construye a partir de las transcripciones del
    corpus, preservando la glotalizacion fonemica del quechua (p' t' ch' k' q').

Lee los datos desde ./data/metadata.csv y exporta a ./outputs_mms/.

Uso (en la maquina con GPU):
    python3 2_train_mms.py

Variables de entorno opcionales:
    MODEL_NAME          modelo base MMS            (def. facebook/mms-1b-all)
    TARGET_LANG         etiqueta del adaptador     (def. qxp)
    MAX_TRAIN_SAMPLES   tope de ejemplos (0 = todos) (def. 0 = todos)
    NUM_EPOCHS          epocas de entrenamiento    (def. 4)
    BATCH_SIZE          lote por dispositivo       (def. 16)
    LEARNING_RATE       tasa de aprendizaje        (def. 1e-3  tipica de adaptador)
    EVAL_FRACTION       fraccion held-out para WER (def. 0.1)
    OUTPUT_DIR          carpeta de salida          (def. outputs_mms)
"""

import json
import os
import re
from pathlib import Path

import torch

# ----------------------------------------------------------------------------
# CONFIGURACION Y RUTAS
# ----------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / os.environ.get("OUTPUT_DIR", "outputs_mms")

MODEL_NAME = os.environ.get("MODEL_NAME", "facebook/mms-1b-all")
TARGET_LANG = os.environ.get("TARGET_LANG", "qxp")  # etiqueta del adaptador de idioma
SAMPLING_RATE = 16000

MAX_TRAIN_SAMPLES = int(os.environ.get("MAX_TRAIN_SAMPLES", "0"))  # 0 = usar todos
NUM_EPOCHS = float(os.environ.get("NUM_EPOCHS", "4"))
# MMS-1B es grande: en una T4 (15 GB) el lote 16 agota la VRAM. Lote 4 + acumulacion 4
# da un lote EFECTIVO de 16 sin OOM. En A100/L4 puedes subir BATCH_SIZE y bajar GRAD_ACCUM.
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "4"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "1e-3"))
EVAL_FRACTION = float(os.environ.get("EVAL_FRACTION", "0.1"))
# Si se da (p.ej. metadata_eval.csv), se usa ESE CSV como held-out FIJO en vez del
# muestreo aleatorio. Permite medir el WER sobre el split TEST oficial y comparar corridas.
EVAL_CSV = os.environ.get("EVAL_CSV", "")

# Caracteres que NO se pronuncian y se quitan del texto para construir el vocabulario.
# OJO: el apostrofo (') se CONSERVA porque marca la glotalizacion fonemica (p' q' ...).
CHARS_A_IGNORAR = r"[\,\?\.\!\-\;\:\"\“\”\%\‘\”\�\(\)\¿\¡]"


def configurar_dispositivo():
    """Detecta GPU/CPU y la precision optima.

    Devuelve (device, usar_fp16, usar_bf16):
      - T4 (Colab/Kaggle gratis) NO soporta bf16 -> fp16.
      - A100/L4 (Colab Pro) SI -> bf16 (mas estable, sin overflow de loss).
    """
    if torch.cuda.is_available():
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        # bf16 nativo solo en GPUs con compute capability >= 8 (A100/L4). La T4 (7.5)
        # lo EMULA (lento): ahi usamos fp16, que si es nativo y rapido.
        bf16_ok = torch.cuda.get_device_capability()[0] >= 8
        precision = "bf16" if bf16_ok else "fp16"
        print(f"GPU: {torch.cuda.get_device_name(0)} ({total_gb:.1f} GB) — precision {precision}")
        return "cuda", (not bf16_ok), bf16_ok
    print("Sin GPU: se entrena en CPU (muy lento para MMS-1B; pensado para GPU).")
    return "cpu", False, False


def cargar_dataframe(nombre="metadata.csv", limitar=True):
    """Carga ./data/<nombre> como DataFrame con columnas audio (ruta abs) y text."""
    import pandas as pd

    candidatos = list(DATA_DIR.rglob(nombre))
    if not candidatos:
        raise FileNotFoundError(
            f"No se encontro ./data/{nombre}. Ejecuta primero build_asr_metadata.py (o 1_setup_data.py)."
        )
    meta_path = candidatos[0]
    base = meta_path.parent

    df = pd.read_csv(meta_path)
    if not {"audio_path", "text"}.issubset(df.columns):
        raise ValueError(f"{nombre} debe tener las columnas: audio_path,text")

    # Sin resolve(): si la ruta ya es absoluta (caso nube), se usa tal cual; resolver
    # cada ruta en el mount FUSE de Kaggle sobre miles de archivos es lentisimo.
    df["audio"] = df["audio_path"].apply(lambda p: p if os.path.isabs(p) else str(base / p))
    df = df[["audio", "text"]]
    if limitar and MAX_TRAIN_SAMPLES > 0:
        df = df.head(MAX_TRAIN_SAMPLES)
    return df


def normalizar_texto(texto):
    """Minusculas y limpieza de puntuacion NO pronunciada, preservando la glotalizacion."""
    texto = str(texto).lower()
    texto = re.sub(CHARS_A_IGNORAR, "", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def construir_vocabulario(textos):
    """Construye el vocabulario CTC a partir de los caracteres del corpus."""
    todos = set()
    for t in textos:
        todos.update(list(t))
    # El espacio se representa con el delimitador de palabra '|'.
    vocab = sorted(todos - {" "})
    vocab_dict = {c: i for i, c in enumerate(vocab)}
    vocab_dict["|"] = len(vocab_dict)  # delimitador de palabra
    vocab_dict["[UNK]"] = len(vocab_dict)
    vocab_dict["[PAD]"] = len(vocab_dict)
    return vocab_dict


def main():
    from dataclasses import dataclass
    from typing import Any, Dict, List, Union

    import evaluate
    import librosa
    from datasets import Dataset
    from transformers import (
        Trainer,
        TrainingArguments,
        Wav2Vec2CTCTokenizer,
        Wav2Vec2FeatureExtractor,
        Wav2Vec2ForCTC,
        Wav2Vec2Processor,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device, usar_fp16, usar_bf16 = configurar_dispositivo()
    # num_proc=1 por defecto: el multiprocessing de .map CRASHEA en algunos contenedores
    # de Kaggle ("BufferError: ... object cannot be re-sized" al serializar entre procesos).
    # Es mas lento pero FIABLE. Subelo con NUM_PROC=4 solo si tu entorno lo tolera.
    num_proc = int(os.environ.get("NUM_PROC", "1"))

    # ----- Datos y normalizacion -----
    df = cargar_dataframe()
    df["text"] = df["text"].apply(normalizar_texto)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    print(f"Ejemplos tras normalizar: {len(df)}")

    # Eval: si EVAL_CSV apunta a un CSV fijo (p.ej. el split TEST oficial), se usa ese
    # como held-out (comparable entre corridas). Si no, se parte un 10% al azar.
    if EVAL_CSV:
        df_eval = cargar_dataframe(EVAL_CSV, limitar=False)
        df_eval["text"] = df_eval["text"].apply(normalizar_texto)
        df_eval = df_eval[df_eval["text"].str.len() > 0].reset_index(drop=True)
        ds_train = Dataset.from_pandas(df, preserve_index=False)
        ds_eval = Dataset.from_pandas(df_eval, preserve_index=False)
        print(f"Eval FIJO desde data/{EVAL_CSV}")
    else:
        # Particion held-out aleatoria (muestreo fijo con seed).
        ds_full = Dataset.from_pandas(df, preserve_index=False)
        if 0.0 < EVAL_FRACTION < 0.5 and len(ds_full) > 10:
            split = ds_full.train_test_split(test_size=EVAL_FRACTION, seed=42)
            ds_train, ds_eval = split["train"], split["test"]
        else:
            ds_train, ds_eval = ds_full, None
    print(f"Train: {len(ds_train)}  |  Eval: {len(ds_eval) if ds_eval else 0}")

    # ----- Vocabulario y procesador -----
    vocab_dict = construir_vocabulario(ds_train["text"])
    vocab_path = OUTPUT_DIR / "vocab.json"
    # MMS organiza el vocabulario por idioma: { TARGET_LANG: {char: id, ...} }.
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump({TARGET_LANG: vocab_dict}, f, ensure_ascii=False, indent=2)
    print(f"Vocabulario ({len(vocab_dict)} tokens) guardado en {vocab_path.name}")

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_path),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
        target_lang=TARGET_LANG,
    )
    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=SAMPLING_RATE,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=True,
    )
    processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)

    # ----- Preparacion de features (audio -> input_values ; texto -> labels) -----
    def preparar(batch):
        # Robusto: si un mp3 esta corrupto o no se puede leer, se marca vacio y se
        # filtra despues (un solo audio malo no debe tumbar toda la corrida).
        try:
            array, _ = librosa.load(batch["audio"], sr=SAMPLING_RATE, mono=True)
            batch["input_values"] = processor(array, sampling_rate=SAMPLING_RATE).input_values[0]
            batch["labels"] = processor(text=batch["text"]).input_ids
        except Exception as e:
            print(f"  [aviso] audio omitido ({batch['audio']}): {e}")
            batch["input_values"] = []
            batch["labels"] = []
        return batch

    ds_train = ds_train.map(preparar, remove_columns=ds_train.column_names,
                            num_proc=num_proc, desc="Features (train)")
    ds_train = ds_train.filter(lambda x: len(x["input_values"]) > 0)
    if ds_eval is not None:
        ds_eval = ds_eval.map(preparar, remove_columns=ds_eval.column_names,
                              num_proc=num_proc, desc="Features (eval)")
        ds_eval = ds_eval.filter(lambda x: len(x["input_values"]) > 0)
    print(f"Tras extraer features -> Train: {len(ds_train)}  |  Eval: {len(ds_eval) if ds_eval else 0}")

    # ----- Collator CTC -----
    @dataclass
    class DataCollatorCTCWithPadding:
        processor: Any
        padding: Union[bool, str] = True

        def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
            input_features = [{"input_values": f["input_values"]} for f in features]
            label_features = [{"input_ids": f["labels"]} for f in features]
            batch = self.processor.pad(input_features, padding=self.padding, return_tensors="pt")
            labels_batch = self.processor.pad(
                labels=label_features, padding=self.padding, return_tensors="pt"
            )
            labels = labels_batch["input_ids"].masked_fill(
                labels_batch.attention_mask.ne(1), -100
            )
            batch["labels"] = labels
            return batch

    collator = DataCollatorCTCWithPadding(processor=processor)

    # ----- Metrica WER -----
    wer_metric = evaluate.load("wer")

    def preprocess_logits_for_metrics(logits, labels):
        # CLAVE para la nube: hace el argmax EN GPU, asi el Trainer solo acumula los
        # ids (N, T) y no los logits completos (N, T, vocab). Sin esto, evaluar mas
        # de ~400 ejemplos agota la RAM/VRAM de un T4 (OOM).
        return logits.argmax(dim=-1)

    def compute_metrics(pred):
        pred_ids = pred.predictions
        pred.label_ids[pred.label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.batch_decode(pred_ids)
        label_str = processor.batch_decode(pred.label_ids, group_tokens=False)
        wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    # ----- Modelo MMS: cargar base de 1B y entrenar SOLO el adaptador -----
    print(f"Cargando modelo base {MODEL_NAME} ...")
    model = Wav2Vec2ForCTC.from_pretrained(
        MODEL_NAME,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        feat_proj_dropout=0.0,
        layerdrop=0.0,
        ctc_loss_reduction="mean",
        pad_token_id=processor.tokenizer.pad_token_id,
        vocab_size=len(processor.tokenizer),
        ignore_mismatched_sizes=True,
    )
    # Inicializa un adaptador nuevo para TARGET_LANG, congela la base de 1B y
    # deja entrenables SOLO los pesos del adaptador (estrategia oficial de MMS).
    model.init_adapter_layers()
    model.freeze_base_model()
    adapter_weights = model._get_adapters()
    for param in adapter_weights.values():
        param.requires_grad = True
    n_entrenables = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parametros entrenables (solo adaptador): {n_entrenables:,}")

    # ----- Argumentos de entrenamiento (GPU robusta, sin tope de VRAM) -----
    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=max(1, BATCH_SIZE // 2),
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        warmup_steps=100,
        num_train_epochs=NUM_EPOCHS,
        fp16=usar_fp16,
        bf16=usar_bf16,
        group_by_length=True,         # agrupa por duracion: lotes mas eficientes
        dataloader_num_workers=num_proc,
        eval_strategy="epoch" if ds_eval is not None else "no",
        eval_accumulation_steps=10,   # mueve predicciones a CPU por tandas (menos VRAM)
        save_strategy="epoch",
        save_total_limit=1,           # 1 checkpoint: evita llenar el disco de la nube
        load_best_model_at_end=ds_eval is not None,
        metric_for_best_model="wer",
        greater_is_better=False,      # menor WER es mejor
        logging_steps=25,
        report_to=[],
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_train,
        eval_dataset=ds_eval,
        data_collator=collator,
        compute_metrics=compute_metrics if ds_eval is not None else None,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics if ds_eval is not None else None,
        processing_class=processor,
    )

    print("Iniciando entrenamiento del adaptador MMS...")
    resultado = trainer.train()

    # ----- Evaluacion final de WER -----
    wer_final = None
    if ds_eval is not None:
        metricas_eval = trainer.evaluate()
        wer_final = metricas_eval.get("eval_wer")
        print(f"WER en held-out: {wer_final:.2f} %")

    # ----- Exportar modelo, adaptador y metricas -----
    print(f"Guardando modelo y procesador en {OUTPUT_DIR.name}/modelo_quechua_mms/ ...")
    destino = OUTPUT_DIR / "modelo_quechua_mms"
    model.save_pretrained(destino)
    processor.save_pretrained(destino)

    metricas = {
        "modelo": MODEL_NAME,
        "estrategia": "adaptador MMS (base congelada)",
        "target_lang": TARGET_LANG,
        "dispositivo": device,
        "ejemplos_entrenamiento": len(ds_train),
        "ejemplos_eval": len(ds_eval) if ds_eval is not None else 0,
        "num_epochs": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "parametros_entrenables": int(n_entrenables),
        "train_loss": float(resultado.training_loss),
        "wer_held_out": float(wer_final) if wer_final is not None else None,
        "runtime_segundos": float(resultado.metrics.get("train_runtime", 0.0)),
    }
    with open(OUTPUT_DIR / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)

    print(f"Listo. Resultados en {OUTPUT_DIR.name}/")
    print(json.dumps(metricas, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
