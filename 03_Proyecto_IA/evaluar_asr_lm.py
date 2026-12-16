"""
evaluar_asr_lm.py — Evalua el ASR con y sin modelo de lenguaje (KenLM) y compara el WER.

Mide el WER del ASR ya entrenado sobre el conjunto de evaluacion de DOS formas:
  1. Decodificacion VORAZ (greedy argmax)            -> WER base (el del entrenamiento).
  2. Decodificacion con n-grama KenLM + pyctcdecode  -> WER mejorado.

Es el truco estandar para bajar el WER en ASR-CTC SIN reentrenar el modelo acustico:
el LM reordena las hipotesis usando la probabilidad del quechua ESCRITO. Sirve de
ablacion para la tesis: "voraz" vs "con LM" sobre el MISMO test oficial.

Variables de entorno:
  MODEL_DIR    carpeta del modelo ASR entrenado (config+pesos+tokenizer+vocab).
               Si no se da, usa MODEL_NAME + adaptador TARGET_LANG (modelo base).
  MODEL_NAME   base MMS si no hay MODEL_DIR (def. facebook/mms-1b-all).
  TARGET_LANG  etiqueta del adaptador (def. qxp), solo si no hay MODEL_DIR.
  EVAL_CSV     CSV de evaluacion en ./data (cols audio_path,text). Def. metadata_eval.csv.
  LM_ARPA      ruta al n-grama KenLM (.arpa o .bin). Sin ella, solo mide el WER voraz.
  ALPHA,BETA   peso del LM y de la longitud en pyctcdecode (def. 0.5 y 1.5).
  BEAM         ancho de haz del decodificador con LM (def. 100).

Salida: imprime WER voraz vs WER con LM (+mejora) y escribe metricas_lm.json.
"""

import json
import os
import re
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

MODEL_DIR = os.environ.get("MODEL_DIR", "")
MODEL_NAME = os.environ.get("MODEL_NAME", "facebook/mms-1b-all")
TARGET_LANG = os.environ.get("TARGET_LANG", "qxp")
EVAL_CSV = os.environ.get("EVAL_CSV", "metadata_eval.csv")
LM_ARPA = os.environ.get("LM_ARPA", "")
ALPHA = float(os.environ.get("ALPHA", "0.5"))
BETA = float(os.environ.get("BETA", "1.5"))
BEAM = int(os.environ.get("BEAM", "100"))

SAMPLING_RATE = 16000
# Mismo criterio de normalizacion que 2_train_mms.py (conserva el apostrofo glotal).
CHARS_A_IGNORAR = r"[\,\?\.\!\-\;\:\"\“\”\%\‘\”\�\(\)\¿\¡]"


def normalizar_texto(texto):
    texto = str(texto).lower()
    texto = re.sub(CHARS_A_IGNORAR, "", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def cargar_eval():
    """Lee ./data/<EVAL_CSV> (audio_path,text) con rutas absolutas y texto normalizado."""
    import pandas as pd

    cand = list(DATA_DIR.rglob(EVAL_CSV))
    if not cand:
        raise FileNotFoundError(
            f"No se encontro data/{EVAL_CSV}. Genera el eval con build_asr_metadata.py "
            "(SOLO_SALUD=1 SPLIT=test OUT=metadata_eval.csv)."
        )
    meta = cand[0]
    base = meta.parent
    df = pd.read_csv(meta)
    df["audio"] = df["audio_path"].apply(lambda p: p if os.path.isabs(p) else str(base / p))
    df["text"] = df["text"].apply(normalizar_texto)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df


def main():
    import evaluate
    import librosa
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {device}")

    # ----- Modelo + procesador -----
    if MODEL_DIR:
        print(f"Modelo entrenado: {MODEL_DIR}")
        processor = AutoProcessor.from_pretrained(MODEL_DIR)
        model = Wav2Vec2ForCTC.from_pretrained(MODEL_DIR).to(device).eval()
    else:
        print(f"Modelo base {MODEL_NAME} + adaptador '{TARGET_LANG}'")
        processor = AutoProcessor.from_pretrained(MODEL_NAME)
        processor.tokenizer.set_target_lang(TARGET_LANG)
        model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME).to(device).eval()
        model.load_adapter(TARGET_LANG)

    df = cargar_eval()
    print(f"Ejemplos de evaluacion: {len(df)}")

    # ----- Logits de cada ejemplo (una pasada por el acustico) -----
    refs, logits_list = [], []
    for i, r in enumerate(df.itertuples(index=False), 1):
        array, _ = librosa.load(r.audio, sr=SAMPLING_RATE, mono=True)
        inp = processor(array, sampling_rate=SAMPLING_RATE, return_tensors="pt").input_values.to(device)
        with torch.no_grad():
            lg = model(inp).logits[0].cpu().numpy()
        logits_list.append(lg)
        refs.append(r.text)
        if i % 200 == 0:
            print(f"  ...{i}/{len(df)} audios procesados")

    wer_metric = evaluate.load("wer")

    # ----- 1) WER VORAZ (greedy argmax) -----
    pred_greedy = []
    for lg in logits_list:
        ids = torch.tensor(lg.argmax(axis=-1)).unsqueeze(0)
        pred_greedy.append(processor.batch_decode(ids)[0].strip())
    wer_greedy = 100 * wer_metric.compute(predictions=pred_greedy, references=refs)
    print(f"\n>>> WER VORAZ (greedy): {wer_greedy:.2f} %")

    resultado = {
        "modelo": MODEL_DIR or f"{MODEL_NAME}+{TARGET_LANG}",
        "eval_csv": EVAL_CSV,
        "ejemplos_eval": len(df),
        "wer_greedy": round(wer_greedy, 2),
    }

    # ----- 2) WER con LM (KenLM + pyctcdecode) -----
    if LM_ARPA and Path(LM_ARPA).exists():
        from pyctcdecode import build_ctcdecoder
        from transformers import Wav2Vec2ProcessorWithLM

        # Etiquetas = vocab del tokenizer ordenado por id (receta oficial de HF).
        vocab = processor.tokenizer.get_vocab()
        labels = [tok for tok, _ in sorted(vocab.items(), key=lambda x: x[1])]
        decoder = build_ctcdecoder(labels, kenlm_model_path=LM_ARPA, alpha=ALPHA, beta=BETA)
        proc_lm = Wav2Vec2ProcessorWithLM(
            feature_extractor=processor.feature_extractor,
            tokenizer=processor.tokenizer,
            decoder=decoder,
        )
        pred_lm = [proc_lm.decode(lg, beam_width=BEAM).text.strip() for lg in logits_list]
        wer_lm = 100 * wer_metric.compute(predictions=pred_lm, references=refs)
        print(f">>> WER con LM (KenLM): {wer_lm:.2f} %   (alpha={ALPHA}, beta={BETA}, beam={BEAM})")
        print(f">>> MEJORA: {wer_greedy - wer_lm:+.2f} puntos de WER")
        resultado.update({
            "wer_lm": round(wer_lm, 2),
            "mejora_puntos": round(wer_greedy - wer_lm, 2),
            "lm_arpa": str(LM_ARPA), "alpha": ALPHA, "beta": BETA, "beam": BEAM,
        })

        # Muestra un par de ejemplos para la tesis (voraz vs LM vs referencia).
        print("\nEjemplos (ref | voraz | con LM):")
        for j in range(min(3, len(refs))):
            print(f"  REF  : {refs[j]}")
            print(f"  VORAZ: {pred_greedy[j]}")
            print(f"  LM   : {pred_lm[j]}\n")
    else:
        print("\n(LM_ARPA no dado o inexistente: se omite la parte con LM.)")

    salida = (Path(MODEL_DIR) if MODEL_DIR and Path(MODEL_DIR).is_dir() else DATA_DIR) / "metricas_lm.json"
    try:
        with open(salida, "w", encoding="utf-8") as f:
            json.dump(resultado, f, indent=2, ensure_ascii=False)
        print(f"Metricas guardadas en: {salida}")
    except Exception as e:
        print(f"(no se pudo guardar metricas_lm.json: {e})")
    print(json.dumps(resultado, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
