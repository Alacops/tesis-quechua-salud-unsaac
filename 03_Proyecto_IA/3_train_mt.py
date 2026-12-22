"""
3_train_mt.py — Fine-tuning del TRADUCTOR espanol<->quechua con Meta NLLB (paso 2).

Pieza [2] del pipeline de la tesis (ASR -> MT -> TTS). Es la version "robusta"
del traductor, pensada para una maquina con GPU: AFINA el modelo multilingue
**NLLB-200** de Meta sobre un corpus clinico paralelo espanol-quechua.

Por que NLLB para la tesis:
  - NLLB-200 traduce 200+ idiomas e incluye **quechua sur nativo** (`quy_Latn`,
    Ayacucho, de la familia del cusqueno). Partimos de un modelo que YA traduce
    quechua -> mejor BLEU/chrF con menos datos.
  - Se afina en AMBOS sentidos (es->qu y qu->es) para la traduccion bidireccional
    que pide el titulo de la tesis.

Relacion con la demo:
  - demo_pipeline_mt.py  = version SIMPLE (inferencia, CPU, sin entrenar) para clase.
  - 3_train_mt.py (este) = version ROBUSTA (afina en GPU) para el resultado de tesis.

Datos: ./data/parallel_es_qu.csv con columnas  es,qu  (una fila por par de
frases alineadas espanol/quechua del dominio salud). El objetivo clinico es el
cusqueno (quz); el corpus paralelo es parte del aporte de la tesis.

Uso (en la maquina con GPU):
    python3 3_train_mt.py

Variables de entorno opcionales:
    MODEL_NAME        modelo base NLLB     (def. facebook/nllb-200-distilled-600M;
                                            robusta: facebook/nllb-200-distilled-1.3B)
    PARALLEL_CSV      corpus paralelo      (def. data/parallel_es_qu.csv)
    QUECHUA_LANG      codigo NLLB quechua  (def. quy_Latn)
    MAX_TRAIN_SAMPLES tope de pares (0=todos) (def. 0)
    NUM_EPOCHS        epocas               (def. 3)
    BATCH_SIZE        lote por dispositivo (def. 8)
    GRAD_ACCUM        acumulacion de grad. (def. 1; batch efectivo = BATCH_SIZE*GRAD_ACCUM)
    LEARNING_RATE     tasa de aprendizaje  (def. 2e-5)
    LABEL_SMOOTHING   suavizado de etiquetas (def. 0.0; 0.1 regulariza contra el sobreajuste)
    METRIC_BEST       metrica del mejor ckpt (def. bleu; opcion: chrf)
    NUM_BEAMS         haz en la generacion (def. 1; 4-5 mejora BLEU pero evalua mas lento)
    SAVE_ONLY_MODEL   1=checkpoints sin optimizador, ~3x menos disco (def. 0)
    EVAL_FRACTION     held-out para BLEU   (def. 0.1)
    OUTPUT_DIR        carpeta de salida    (def. outputs_mt)
"""

import json
import os
from pathlib import Path

import torch

# ----------------------------------------------------------------------------
# CONFIGURACION Y RUTAS
# ----------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / os.environ.get("OUTPUT_DIR", "outputs_mt")

MODEL_NAME = os.environ.get("MODEL_NAME", "facebook/nllb-200-distilled-600M")
PARALLEL_CSV = os.environ.get("PARALLEL_CSV", str(DATA_DIR / "parallel_es_qu.csv"))
ESPANOL = "spa_Latn"
QUECHUA = os.environ.get("QUECHUA_LANG", "quy_Latn")
MAX_LEN = 128

MAX_TRAIN_SAMPLES = int(os.environ.get("MAX_TRAIN_SAMPLES", "0"))  # 0 = todos
NUM_EPOCHS = float(os.environ.get("NUM_EPOCHS", "3"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "8"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "1"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "2e-5"))
LABEL_SMOOTHING = float(os.environ.get("LABEL_SMOOTHING", "0.0"))
METRIC_BEST = os.environ.get("METRIC_BEST", "bleu")  # "bleu" o "chrf"
NUM_BEAMS = int(os.environ.get("NUM_BEAMS", "1"))
# Guarda SOLO los pesos en cada checkpoint (sin optimizador/scheduler/rng): ~3x menos
# disco. No permite reanudar, pero aqui solo queremos el mejor modelo (load_best). Clave
# en Kaggle, cuyo disco de 20 GB se llena con los checkpoints completos (~7 GB c/u) de NLLB.
SAVE_ONLY_MODEL = os.environ.get("SAVE_ONLY_MODEL", "0") == "1"
EVAL_FRACTION = float(os.environ.get("EVAL_FRACTION", "0.1"))
# Para corpus GRANDE: limita el tamaño del eval (para generar rapido) y evalua por
# PASOS en vez de por epoca, para cazar el pico de BLEU antes del sobreajuste (el MT
# satura pronto). 0 = comportamiento clasico (eval por epoca, sin tope).
EVAL_MAX = int(os.environ.get("EVAL_MAX", "0"))
EVAL_STEPS = int(os.environ.get("EVAL_STEPS", "0"))


def configurar_dispositivo():
    """Detecta GPU/CPU y la precision optima (bf16 en A100/L4; fp16 en T4)."""
    if torch.cuda.is_available():
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        # bf16 nativo solo en compute capability >= 8 (A100/L4); la T4 lo emula (lento).
        bf16_ok = torch.cuda.get_device_capability()[0] >= 8
        precision = "bf16" if bf16_ok else "fp16"
        print(f"GPU: {torch.cuda.get_device_name(0)} ({total_gb:.1f} GB) — precision {precision}")
        return "cuda", (not bf16_ok), bf16_ok
    print("Sin GPU: se entrena en CPU (lento para NLLB; este script es para GPU).")
    return "cpu", False, False


def cargar_pares():
    """Carga el corpus paralelo es,qu. Si no existe, explica el formato y aborta."""
    import pandas as pd

    csv = Path(PARALLEL_CSV)
    if not csv.exists():
        raise FileNotFoundError(
            f"No se encontro el corpus paralelo: {csv}\n"
            "  Crea un CSV con DOS columnas (una fila por par de frases alineadas):\n\n"
            "      es,qu\n"
            "      ¿Dónde le duele?,Maypin nanasunki?\n"
            "      Tome esta pastilla cada ocho horas.,Kay hampita pusaq horamanta ujyay.\n\n"
            "  es = espanol, qu = quechua (cusqueno/quz del dominio salud). Este corpus\n"
            "  clinico paralelo es parte del aporte de la tesis; puede partir de frases\n"
            "  validadas con hablantes nativos (Anexo 2) y de fuentes publicas es-quy."
        )
    df = pd.read_csv(csv)
    if not {"es", "qu"}.issubset(df.columns):
        raise ValueError("parallel_es_qu.csv debe tener las columnas: es,qu")
    df = df[["es", "qu"]].dropna()
    df = df[(df["es"].str.strip() != "") & (df["qu"].str.strip() != "")]
    if MAX_TRAIN_SAMPLES > 0:
        df = df.head(MAX_TRAIN_SAMPLES)
    return df.reset_index(drop=True)


def main():
    import evaluate
    import numpy as np
    from datasets import Dataset
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device, usar_fp16, usar_bf16 = configurar_dispositivo()

    # ----- Datos -----
    # Se PARTE primero por PAR (no por ejemplo) para que una misma frase no quede a la
    # vez en train y eval (anti-fuga). El TRAIN es bidireccional (es<->qu); la EVAL se
    # mide SOLO en qu->es, la direccion clinica que lee el medico. Asi el BLEU es
    # honesto: al generar en una sola direccion se puede forzar el idioma destino
    # (forced_bos) y no mezclar lenguas en la metrica.
    df = cargar_pares()
    print(f"Pares paralelos: {len(df)}")
    if 0.0 < EVAL_FRACTION < 0.5 and len(df) > 10:
        df_split = Dataset.from_pandas(df, preserve_index=False).train_test_split(
            test_size=EVAL_FRACTION, seed=42
        )
        df_train = df_split["train"].to_pandas()
        df_eval = df_split["test"].to_pandas()
    else:
        df_train, df_eval = df, None

    # Con corpus grande, el eval completo (0.1) es enorme y generar el BLEU seria lentisimo.
    if df_eval is not None and EVAL_MAX > 0 and len(df_eval) > EVAL_MAX:
        df_eval = df_eval.head(EVAL_MAX)
        print(f"Eval limitado a {len(df_eval)} pares (EVAL_MAX) para generar rapido.")

    ejemplos = []
    for _, r in df_train.iterrows():
        ejemplos.append({"src": r["es"], "tgt": r["qu"], "src_lang": ESPANOL, "tgt_lang": QUECHUA})
        ejemplos.append({"src": r["qu"], "tgt": r["es"], "src_lang": QUECHUA, "tgt_lang": ESPANOL})
    ds_train = Dataset.from_list(ejemplos)

    ds_eval = None
    if df_eval is not None:
        eval_rows = [{"src": r["qu"], "tgt": r["es"], "src_lang": QUECHUA, "tgt_lang": ESPANOL}
                     for _, r in df_eval.iterrows()]
        ds_eval = Dataset.from_list(eval_rows)
    print(f"Train (bidireccional): {len(ds_train)}  |  Eval (qu->es): {len(ds_eval) if ds_eval else 0}")

    # ----- Tokenizador y modelo -----
    print(f"Cargando modelo base {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    def tokenizar(batch):
        # NLLB necesita el idioma de ORIGEN en el tokenizador. Los labels se
        # tokenizan poniendo src_lang = idioma DESTINO para que lleven su prefijo.
        entradas = {"input_ids": [], "attention_mask": [], "labels": []}
        for src, tgt, sl, tl in zip(batch["src"], batch["tgt"], batch["src_lang"], batch["tgt_lang"]):
            tokenizer.src_lang = sl
            enc = tokenizer(src, max_length=MAX_LEN, truncation=True)
            tokenizer.src_lang = tl
            lab = tokenizer(tgt, max_length=MAX_LEN, truncation=True)
            entradas["input_ids"].append(enc["input_ids"])
            entradas["attention_mask"].append(enc["attention_mask"])
            entradas["labels"].append(lab["input_ids"])
        return entradas

    ds_train = ds_train.map(tokenizar, batched=True, remove_columns=ds_train.column_names,
                            desc="Tokenizando (train)")
    if ds_eval is not None:
        ds_eval = ds_eval.map(tokenizar, batched=True, remove_columns=ds_eval.column_names,
                              desc="Tokenizando (eval)")

    collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # La eval es qu->es: forzamos el token de idioma destino (espanol) al generar,
    # de lo contrario NLLB puede generar en otra lengua y el BLEU seria falso.
    id_espanol = tokenizer.convert_tokens_to_ids(ESPANOL)
    model.generation_config.forced_bos_token_id = id_espanol

    # ----- Metricas: BLEU y chrF (sacrebleu) -----
    try:
        bleu_metric = evaluate.load("sacrebleu")
        chrf_metric = evaluate.load("chrf")
    except Exception as e:
        print(f"[aviso] No se pudieron cargar las metricas sacrebleu/chrf ({e}). "
              "Instala: pip install sacrebleu")
        bleu_metric = chrf_metric = None

    def compute_metrics(pred):
        if bleu_metric is None:
            return {}
        preds = pred.predictions
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.argmax(preds, axis=-1) if preds.ndim == 3 else preds
        labels = pred.label_ids
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        pred_str = tokenizer.batch_decode(preds, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(labels, skip_special_tokens=True)
        bleu = bleu_metric.compute(predictions=pred_str, references=[[l] for l in label_str])
        chrf = chrf_metric.compute(predictions=pred_str, references=[[l] for l in label_str])
        return {"bleu": round(bleu["score"], 2), "chrf": round(chrf["score"], 2)}

    # ----- Argumentos de entrenamiento (GPU robusta) -----
    # Si EVAL_STEPS>0, se evalua/guarda por PASOS (caza el pico antes del sobreajuste);
    # si no, por epoca (clasico). load_best_model_at_end se queda con el mejor por BLEU.
    _eval_cada = EVAL_STEPS if (EVAL_STEPS > 0 and ds_eval is not None) else 0
    _estrategia = "steps" if _eval_cada > 0 else ("epoch" if ds_eval is not None else "no")
    args = Seq2SeqTrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        warmup_ratio=0.05,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=0.01,
        label_smoothing_factor=LABEL_SMOOTHING,
        fp16=usar_fp16,
        bf16=usar_bf16,
        dataloader_num_workers=max(1, min(4, (os.cpu_count() or 2))),
        predict_with_generate=True,
        generation_max_length=MAX_LEN,
        generation_num_beams=NUM_BEAMS,
        eval_strategy=_estrategia,
        eval_steps=(_eval_cada or None),
        save_strategy=("steps" if _eval_cada > 0 else "epoch"),
        save_steps=(_eval_cada or None),
        save_total_limit=2,
        save_only_model=SAVE_ONLY_MODEL,
        load_best_model_at_end=ds_eval is not None,
        metric_for_best_model=METRIC_BEST,
        greater_is_better=True,
        logging_steps=25,
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=ds_train,
        eval_dataset=ds_eval,
        data_collator=collator,
        compute_metrics=compute_metrics if ds_eval is not None else None,
        processing_class=tokenizer,
    )

    print("Iniciando el afinado del traductor NLLB (bidireccional)...")
    resultado = trainer.train()

    metricas_eval = {}
    if ds_eval is not None:
        metricas_eval = trainer.evaluate()
        print(f"BLEU: {metricas_eval.get('eval_bleu')}  |  chrF: {metricas_eval.get('eval_chrf')}")

    # ----- Exportar modelo y metricas -----
    destino = OUTPUT_DIR / "modelo_traductor_es_qu"
    print(f"Guardando modelo y tokenizador en {destino.relative_to(PROJECT_DIR)}/ ...")
    model.save_pretrained(destino)
    tokenizer.save_pretrained(destino)

    metricas = {
        "modelo": MODEL_NAME,
        "tarea": "traduccion bidireccional espanol<->quechua",
        "quechua_lang": QUECHUA,
        "dispositivo": device,
        "pares_paralelos": len(df),
        "ejemplos_train": len(ds_train),
        "ejemplos_eval": len(ds_eval) if ds_eval is not None else 0,
        "num_epochs": NUM_EPOCHS,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "batch_efectivo": BATCH_SIZE * GRAD_ACCUM,
        "learning_rate": LEARNING_RATE,
        "label_smoothing": LABEL_SMOOTHING,
        "metric_best": METRIC_BEST,
        "num_beams": NUM_BEAMS,
        "train_loss": float(resultado.training_loss),
        "bleu": metricas_eval.get("eval_bleu"),
        "chrf": metricas_eval.get("eval_chrf"),
        "runtime_segundos": float(resultado.metrics.get("train_runtime", 0.0)),
    }
    with open(OUTPUT_DIR / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)

    print(f"Listo. Resultados en {OUTPUT_DIR.name}/")
    print(json.dumps(metricas, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
