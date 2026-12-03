"""
demo_pipeline_mms.py — Demostracion de 5 minutos (v2, MMS): DATASET LIMPIO -> MODELO.

Igual que demo_pipeline.py, pero el modelo de IA es **Meta MMS** en vez de
Whisper-tiny. La diferencia clave que se demuestra en clase:

  Whisper NO trae quechua  ->  en la demo v1 se usa el token de espanol como proxy.
  MMS SI trae quechua       ->  facebook/mms-1b-all incluye un adaptador de quechua
                                sur ENTRENADO POR META (p. ej. 'quz' Cusco-Collao,
                                el dialecto objetivo de la tesis). Transcribe quechua
                                SIN que nosotros entrenemos nada.

Por eso esta demo NO entrena: carga MMS, activa su adaptador de quechua nativo y
transcribe audios reales del dataset. Corre en CPU (solo inferencia) y cabe de
sobra en una laptop. Es el demostrador de por que la tesis migra a MMS en su v2.

  [1] DATASET LIMPIO : de que corpus se parte y como quedo tras la limpieza
  [2] PUENTE         : como el dataset limpio alimenta al modelo (metadata.csv)
  [3] MODELO DE IA   : MMS-1B con adaptador de quechua nativo  ->  audio a texto

Uso (dentro del venv con torch/transformers/librosa):
    python3 demo_pipeline_mms.py            # transcribe 3 audios
    N_DEMO=5 python3 demo_pipeline_mms.py   # transcribe 5 audios
    MMS_LANG=quz python3 demo_pipeline_mms.py  # forzar un adaptador concreto
"""

import json
import os
import re
import sys
import warnings
from pathlib import Path

# Salida limpia para la exposicion (silencia avisos informativos, no errores).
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

MODEL_NAME = os.environ.get("MMS_MODEL", "facebook/mms-1b-all")
SAMPLING_RATE = 16000
N_DEMO = int(os.environ.get("N_DEMO", "3"))

# Preferencia de adaptador de quechua. El audio de la demo es qxp (Puno); si MMS
# no trae 'qxp', se usa 'quz' (Cusco-Collao, hermano cercano y objetivo de la
# tesis). Se puede forzar con la variable de entorno MMS_LANG.
LANG_FORZADO = os.environ.get("MMS_LANG", "").strip()
PREFERENCIA_QUECHUA = ["qxp", "quz", "quy", "qwh", "quh", "qvc"]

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


# Puntuacion NO pronunciada que se descarta para medir WER (igual que en el
# entrenamiento). OJO: el apostrofo (') se CONSERVA: marca la glotalizacion
# fonemica del quechua (p' t' ch' k' q'); borrarlo cambiaria la palabra.
_PUNT = r"[\,\?\.\!\-\;\:\"\“\”\%\‘\’\(\)\¿\¡]"


def normalizar(texto):
    """Minusculas + quita puntuacion no pronunciada (preserva glotalizacion)."""
    texto = str(texto).lower()
    texto = re.sub(_PUNT, "", texto)
    return re.sub(r"\s+", " ", texto).strip()


def wer(referencia, hipotesis):
    """Word Error Rate (distancia de edicion por palabra, %), sobre texto normalizado."""
    r = normalizar(referencia).split()
    h = normalizar(hipotesis).split()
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
# [3] MODELO DE IA: MMS con adaptador de quechua nativo -> transcribe
# ---------------------------------------------------------------------------
def elegir_adaptador(tokenizer):
    """Elige el mejor adaptador de quechua disponible en MMS para la demo."""
    disponibles = set(getattr(tokenizer, "vocab", {}).keys())
    if LANG_FORZADO:
        if LANG_FORZADO in disponibles:
            return LANG_FORZADO
        print(f"  [!] El adaptador forzado '{LANG_FORZADO}' no existe en el modelo; "
              f"se elige automaticamente.")
    for cand in PREFERENCIA_QUECHUA:
        if cand in disponibles:
            return cand
    # Ultimo recurso: cualquier adaptador que empiece por 'q'.
    qs = sorted([l for l in disponibles if l.startswith("q")])
    return qs[0] if qs else None


def parte3_modelo(meta_path):
    titulo("[3/3]  MODELO DE IA  MMS-1B (adaptador de quechua NATIVO)  ->  audio a TEXTO")

    try:
        import torch
        import librosa
        import pandas as pd
        from transformers import AutoProcessor, Wav2Vec2ForCTC
    except ModuleNotFoundError as e:
        print(f"  Falta una dependencia: {e}. Activa el venv e instala requirements.txt")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Cargando {MODEL_NAME} (esto NO entrena; solo carga el modelo ya hecho)...")
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    lang = elegir_adaptador(processor.tokenizer)
    if lang is None:
        print("  [X] El modelo no expone adaptadores de quechua. Revisa el modelo base.")
        return
    processor.tokenizer.set_target_lang(lang)
    model.load_adapter(lang)
    nota = "exacto del corpus (Puno)" if lang == "qxp" else "quechua sur (objetivo de la tesis: Cusco)"
    print(f"  Adaptador de quechua activo: '{lang}'  —  {nota}")
    print(f"  Modelo en {device.upper()}.  Transcribiendo {N_DEMO} audios del dataset...")
    print("  (WER sobre texto normalizado: minusculas, sin puntuacion, glotalizacion preservada)\n")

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
        inputs = processor(array, sampling_rate=SAMPLING_RATE, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        ids = torch.argmax(logits, dim=-1)
        pred = processor.batch_decode(ids)[0].strip()
        e = wer(referencia, pred)
        wers.append(e)
        dur = len(array) / SAMPLING_RATE
        print(f"  Audio {i+1}: {Path(row['audio_path']).name}  ({dur:.1f}s)")
        print(f"    REF  (humano) : {referencia}")
        print(f"    PRED (MMS)    : {pred if pred else '(vacio)'}")
        print(f"    WER           : {e:.0f} %\n")

    if wers:
        print(f"  WER promedio en la muestra: {sum(wers)/len(wers):.0f} %")
    return wers


def main():
    print("DEMOSTRACION v2 (MMS)  —  Dataset limpio y su aplicacion en el modelo de IA")
    parte1_dataset()
    meta = parte2_puente()
    wers = None
    if meta is not None:
        wers = parte3_modelo(meta)

    titulo("CIERRE")
    print("  Modelo: Meta MMS (facebook/mms-1b-all) con adaptador de quechua NATIVO.")
    print("  A diferencia de la demo v1 (Whisper-tiny con token de espanol como proxy),")
    print("  MMS YA conoce la fonologia quechua: transcribe sin que entrenemos nada.")
    print("  En la tesis, la v2 AFINA el adaptador sobre el corpus de salud (2_train_mms.py)")
    print("  en una GPU robusta; hoy mostramos la base nativa corriendo 100% local en CPU.")
    print(LINEA)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
