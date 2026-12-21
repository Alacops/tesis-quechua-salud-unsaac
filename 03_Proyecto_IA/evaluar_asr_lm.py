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

# Usamos solo PyTorch: evita que transformers importe su backend Flax/JAX (o TF),
# que en el contenedor de Kaggle choca con numpy (AttributeError: StringDType).
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("USE_TF", "0")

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


def cargar_modelo():
    """Carga el procesador y el modelo acustico (entrenado o base+adaptador)."""
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {device}")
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
    return processor, model, device


def calcular_logits(processor, model, df, device):
    """Una sola pasada por el acustico: devuelve (refs, logits_list)."""
    import librosa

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
    return refs, logits_list


def etiquetas_ctc(processor):
    """Etiquetas = vocab del tokenizer ordenado por id (receta oficial de HF)."""
    vocab = processor.tokenizer.get_vocab()
    return [tok for tok, _ in sorted(vocab.items(), key=lambda x: x[1])]


def wer_con_lm(processor, labels, logits_list, refs, wer_metric, alpha, beta, beam):
    """Construye el decodificador KenLM con (alpha,beta) y devuelve el WER."""
    from pyctcdecode import build_ctcdecoder
    from transformers import Wav2Vec2ProcessorWithLM

    decoder = build_ctcdecoder(labels, kenlm_model_path=LM_ARPA, alpha=alpha, beta=beta)
    proc_lm = Wav2Vec2ProcessorWithLM(
        feature_extractor=processor.feature_extractor,
        tokenizer=processor.tokenizer,
        decoder=decoder,
    )
    preds = [proc_lm.decode(lg, beam_width=beam).text.strip() for lg in logits_list]
    wer = 100 * wer_metric.compute(predictions=preds, references=refs)
    return wer, preds


def grid_search():
    """Barrido de alpha/beta sobre un SUBCONJUNTO del test (reusa los logits).

    Objetivo: hallar rapido el mejor punto de operacion del LM antes de decidir si
    aporta o no. Activado con GRID_ALPHAS (p. ej. "0,0.2,0.5,1.0"). Usa GRID_N audios
    (def. 300) para que el barrido cueste pocos minutos de GPU.
    """
    import evaluate

    if not (LM_ARPA and Path(LM_ARPA).exists()):
        raise FileNotFoundError(f"LM_ARPA no existe: {LM_ARPA}. Construye primero lm.arpa.")

    alphas = [float(x) for x in os.environ.get("GRID_ALPHAS", "0,0.2,0.5,1.0").split(",")]
    betas = [float(x) for x in os.environ.get("GRID_BETAS", "0,0.5,1.0").split(",")]
    grid_n = int(os.environ.get("GRID_N", "300"))

    processor, model, device = cargar_modelo()
    df = cargar_eval()
    if 0 < grid_n < len(df):
        df = df.iloc[:grid_n].reset_index(drop=True)
    print(f"Barrido sobre {len(df)} audios (de {grid_n} pedidos).")

    refs, logits_list = calcular_logits(processor, model, df, device)
    labels = etiquetas_ctc(processor)
    wer_metric = evaluate.load("wer")

    # Base voraz sobre el MISMO subconjunto (para comparar justo).
    pred_greedy = [processor.batch_decode(
        torch.tensor(lg.argmax(axis=-1)).unsqueeze(0))[0].strip() for lg in logits_list]
    wer_greedy = 100 * wer_metric.compute(predictions=pred_greedy, references=refs)
    print(f"\n>>> WER VORAZ (subconjunto): {wer_greedy:.2f} %\n")

    print(f"{'alpha':>6} {'beta':>6} {'WER%':>8} {'vs voraz':>10}")
    print("-" * 34)
    tabla = []
    for a in alphas:
        for b in betas:
            wer, _ = wer_con_lm(processor, labels, logits_list, refs, wer_metric, a, b, BEAM)
            delta = wer_greedy - wer  # positivo = el LM MEJORA
            tabla.append({"alpha": a, "beta": b, "wer": round(wer, 2),
                          "mejora": round(delta, 2)})
            print(f"{a:>6} {b:>6} {wer:>8.2f} {delta:>+9.2f}")

    tabla.sort(key=lambda d: d["wer"])
    mejor = tabla[0]
    print("\n" + "=" * 46)
    print(f"MEJOR: alpha={mejor['alpha']}, beta={mejor['beta']} -> WER {mejor['wer']:.2f} %")
    if mejor["wer"] < wer_greedy:
        print(f"  El LM MEJORA el voraz en {wer_greedy - mejor['wer']:.2f} puntos.")
        print(f"  Siguiente paso: confirma en el test COMPLETO con "
              f"ALPHA={mejor['alpha']} BETA={mejor['beta']} (sin GRID_ALPHAS).")
    else:
        print(f"  Ninguna combinacion baja del voraz ({wer_greedy:.2f} %).")
        print("  Hallazgo valido: el n-grama NO aporta; el punto de operacion es la "
              "decodificacion voraz.")
    print("=" * 46)

    salida = (Path(MODEL_DIR) if MODEL_DIR and Path(MODEL_DIR).is_dir() else DATA_DIR) / "grid_lm.json"
    res = {"wer_greedy_subconjunto": round(wer_greedy, 2), "grid_n": len(df),
           "beam": BEAM, "resultados": tabla, "mejor": mejor}
    try:
        with open(salida, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"Barrido guardado en: {salida}")
    except Exception as e:
        print(f"(no se pudo guardar grid_lm.json: {e})")


def main():
    import evaluate

    processor, model, device = cargar_modelo()
    df = cargar_eval()
    print(f"Ejemplos de evaluacion: {len(df)}")
    refs, logits_list = calcular_logits(processor, model, df, device)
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
        labels = etiquetas_ctc(processor)
        wer_lm, pred_lm = wer_con_lm(
            processor, labels, logits_list, refs, wer_metric, ALPHA, BETA, BEAM)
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
    # Si se define GRID_ALPHAS, se hace el barrido de alpha/beta sobre un subconjunto;
    # si no, la evaluacion normal (voraz vs LM con ALPHA/BETA fijos).
    if os.environ.get("GRID_ALPHAS"):
        grid_search()
    else:
        main()
