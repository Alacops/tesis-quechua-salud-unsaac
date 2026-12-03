"""
demo_pipeline.py — Demostracion de 5 minutos: DATASET LIMPIO -> MODELO DE IA.

Muestra, en una sola corrida y en vivo, la cadena completa que pide el docente:

  [1] DATASET LIMPIO   : de que corpus se parte y como quedo tras la limpieza
  [2] PUENTE           : como el dataset limpio alimenta al modelo (metadata.csv)
  [3] MODELO DE IA     : el Whisper-tiny YA ENTRENADO transcribe audio -> texto

No entrena nada: usa el modelo ya guardado en ./outputs/modelo_quechua_asr/.
Es un DEMOSTRADOR del pipeline (modelo pequeno, pocos pasos, 5 GB VRAM);
la calidad de transcripcion se mejora con mas datos/pasos (ver limitaciones).

Uso (dentro del venv con torch/transformers/librosa):
    python3 demo_pipeline.py            # transcribe 3 audios
    N_DEMO=5 python3 demo_pipeline.py   # transcribe 5 audios
"""

import json
import os
import sys
import warnings
from pathlib import Path

# Silencia los avisos informativos de transformers/torch para una salida limpia
# en la demostracion (no afectan el resultado; solo informan de parametros).
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")
try:
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()
except Exception:
    pass

PROJECT_DIR = Path(__file__).resolve().parent
REPO_DIR = PROJECT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "outputs" / "modelo_quechua_asr"

LANGUAGE = "spanish"   # idioma base (Whisper no trae quechua); se afina sobre quechua
TASK = "transcribe"
SAMPLING_RATE = 16000
N_DEMO = int(os.environ.get("N_DEMO", "3"))

LINEA = "=" * 74


def titulo(txt):
    print("\n" + LINEA)
    print(txt)
    print(LINEA)


def buscar_dataset_limpio():
    """Localiza el CSV del dataset limpio/particionado en el repositorio."""
    for nombre in ("dataset_particionado.csv", "dataset_limpio_docente.csv"):
        hits = list(REPO_DIR.rglob(nombre))
        if hits:
            return hits[0]
    return None


def wer(referencia, hipotesis):
    """Word Error Rate simple (distancia de edicion a nivel palabra, en %)."""
    r = referencia.lower().split()
    h = hipotesis.lower().split()
    # Programacion dinamica (Levenshtein por palabras).
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            coste = 0 if r[i - 1] == h[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + coste)
    return 100.0 * d[len(r)][len(h)] / max(1, len(r))


# ---------------------------------------------------------------------------
# [1] DATASET LIMPIO
# ---------------------------------------------------------------------------
def parte1_dataset():
    titulo("[1/3]  DATASET LIMPIO  (resultado del protocolo de limpieza, Cap. IV)")
    csv = buscar_dataset_limpio()
    if csv is None:
        print("  (No se hallo el CSV del dataset limpio; se muestran las cifras del informe.)")
        print("  Corpus Common Voice 27.0 qxp:  22 727  ->  21 653 clips  (-1 074, 4,7 %)")
        print("  Columnas: 19 -> 20   |   Particion anti-fuga por frase (80/10/10)")
        return

    try:
        import pandas as pd
        df = pd.read_csv(csv)
        print(f"  Archivo: {csv.relative_to(REPO_DIR)}")
        print(f"  Clips aptos para entrenar : {len(df):,}".replace(",", " ")
              + "   (de 22 727 originales; -1 074 outliers IQR = 4,7 %)")
        print(f"  Columnas                  : {df.shape[1]}  (19 -> 20 tras la limpieza)")
        if "split_sentence" in df.columns:
            vc = df["split_sentence"].value_counts()
            tr, va, te = vc.get("train", 0), vc.get("val", 0), vc.get("test", 0)
            print(f"  Particion anti-fuga/frase : train {tr:,} | val {va:,} | test {te:,}"
                  .replace(",", " "))
            # Prueba de no-fuga: ninguna frase en dos particiones.
            fuga = (df.groupby("sentence")["split_sentence"].nunique() > 1).sum()
            print(f"  Fuga entre particiones    : {fuga} frases  (0 = correcto)")
        if "is_healthcare" in df.columns:
            salud = int((df["is_healthcare"] == 1).sum())
            print(f"  Dominio salud (foco tesis): {salud:,} clips "
                  f"({100*salud/len(df):.0f} %)".replace(",", " "))
    except Exception as e:
        print(f"  (No se pudo leer el CSV: {e})")


# ---------------------------------------------------------------------------
# [2] PUENTE: dataset limpio -> metadata que consume el modelo
# ---------------------------------------------------------------------------
def parte2_puente():
    titulo("[2/3]  PUENTE  dataset limpio  ->  entrada del modelo (data/metadata.csv)")
    metas = list(DATA_DIR.rglob("metadata.csv"))
    if not metas:
        print("  No se encontro data/metadata.csv. Ejecuta antes: python3 1_setup_data.py")
        return None
    meta = metas[0]
    import pandas as pd
    df = pd.read_csv(meta)
    print(f"  {meta.relative_to(PROJECT_DIR)}  ->  {len(df)} pares (audio, texto) del dominio SALUD")
    print("  Cada fila: un .wav 16 kHz mono  +  su transcripcion NORMALIZADA en quechua")
    print("  (preserva la glotalizacion fonemica:  p'  t'  ch'  k'  q')\n")
    print("  Ejemplos del metadata.csv:")
    for _, row in df.head(3).iterrows():
        print(f"    - {row['audio_path']}")
        print(f"        texto: {row['text']}")
    return meta


# ---------------------------------------------------------------------------
# [3] MODELO DE IA: transcribe audio -> texto
# ---------------------------------------------------------------------------
def parte3_modelo(meta_path):
    titulo("[3/3]  MODELO DE IA  Whisper-tiny afinado  ->  audio en quechua a TEXTO")

    if not MODEL_DIR.exists():
        print(f"  No existe el modelo entrenado en {MODEL_DIR}.")
        print("  Entrena primero con:  python3 2_train.py")
        return

    print("  Cargando el modelo ya entrenado (sin reentrenar)...")
    try:
        import torch
        import librosa
        import pandas as pd
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
    except ModuleNotFoundError as e:
        print(f"  Falta una dependencia: {e}. Activa el venv e instala requirements.txt")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(MODEL_DIR, language=LANGUAGE, task=TASK)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_DIR).to(device)
    model.eval()
    print(f"  Modelo cargado en {device.upper()}.  Transcribiendo {N_DEMO} audios del dataset...\n")

    base = meta_path.parent
    df = pd.read_csv(meta_path).head(N_DEMO)

    wers = []
    for i, row in df.iterrows():
        ruta = (base / row["audio_path"]).resolve()
        referencia = str(row["text"])
        if not ruta.exists():
            print(f"  [!] No se halla el audio: {ruta}")
            continue
        array, _ = librosa.load(str(ruta), sr=SAMPLING_RATE, mono=True)
        feats = processor.feature_extractor(
            array, sampling_rate=SAMPLING_RATE, return_tensors="pt"
        ).input_features.to(device)
        with torch.no_grad():
            ids = model.generate(feats, language=LANGUAGE, task=TASK, max_new_tokens=128)
        pred = processor.tokenizer.batch_decode(ids, skip_special_tokens=True)[0].strip()
        e = wer(referencia, pred)
        wers.append(e)
        dur = len(array) / SAMPLING_RATE
        print(f"  Audio {i+1}: {Path(row['audio_path']).name}  ({dur:.1f}s)")
        print(f"    REF  (humano) : {referencia}")
        print(f"    PRED (modelo) : {pred if pred else '(vacio)'}")
        print(f"    WER           : {e:.0f} %\n")

    if wers:
        print(f"  WER promedio en la muestra: {sum(wers)/len(wers):.0f} %")


def main():
    print("DEMOSTRACION  —  Dataset limpio y su aplicacion en el modelo de IA (ASR quechua)")
    parte1_dataset()
    meta = parte2_puente()
    if meta is not None:
        parte3_modelo(meta)

    titulo("CIERRE")
    # Lee las metricas reales del entrenamiento, si existen.
    met = PROJECT_DIR / "outputs" / "metricas.json"
    if met.exists():
        m = json.loads(met.read_text(encoding="utf-8"))
        print(f"  Entrenamiento: {m.get('ejemplos_entrenamiento')} ejemplos, "
              f"{m.get('max_steps')} pasos, {m.get('dispositivo')}, "
              f"loss {m.get('train_loss'):.2f}, {m.get('runtime_segundos'):.0f}s")
    print("  Alcance: DEMOSTRADOR del pipeline end-to-end (Whisper-tiny, tope 5 GB VRAM).")
    print("  El WER alto es esperado: pocos pasos/datos. Se reduce con mas pasos,")
    print("  mas datos de salud y modelo mayor (trabajo de la tesis).")
    print(LINEA)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
