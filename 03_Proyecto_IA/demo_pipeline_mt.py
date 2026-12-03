"""
demo_pipeline_mt.py — Demostracion (paso 2 del pipeline): TRADUCCION bidireccional.

El sistema de la tesis es una cadena de 3 piezas:

    [1] ASR   voz quechua  -> texto quechua      (demo_pipeline_mms.py)
    [2] MT    texto        <-> texto             (ESTE script)   <--
    [3] TTS   texto espanol -> voz espanol        (siguiente)

Esta demo cubre la pieza [2]: la TRADUCCION entre espanol y quechua. Igual que
MMS para el habla, Meta publico **NLLB-200**, un traductor entrenado en 200+
idiomas que **incluye quechua sur de forma nativa** (`quy_Latn`, Ayacucho, de la
familia del cusqueno). Traduce en ambos sentidos SIN que entrenemos nada:

    quechua -> espanol : lo que el sistema entiende de lo que dice el PACIENTE
    espanol -> quechua : lo que el sistema le dice al paciente de parte del MEDICO

Corre en CPU (solo inferencia) y cabe en una laptop. Es el demostrador de por que
la tesis usa NLLB como traductor; la version de GPU (3_train_mt.py) lo AFINA sobre
un corpus clinico paralelo espanol-quechua.

Uso (dentro del venv con torch/transformers):
    python3 demo_pipeline_mt.py
    N_DEMO=4 python3 demo_pipeline_mt.py        # mas ejemplos por sentido
    MT_MODEL=facebook/nllb-200-distilled-600M python3 demo_pipeline_mt.py
"""

import os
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
DATA_DIR = PROJECT_DIR / "data"

MODEL_NAME = os.environ.get("MT_MODEL", "facebook/nllb-200-distilled-600M")
N_DEMO = int(os.environ.get("N_DEMO", "3"))

ESPANOL = "spa_Latn"
# Codigo del quechua en NLLB. El objetivo de la tesis es el cusqueno (quz); NLLB
# trae el sureno de Ayacucho (quy_Latn), hermano cercano. Se prefiere quy_Latn.
LANG_FORZADO = os.environ.get("MT_LANG", "").strip()
PREFERENCIA_QUECHUA = ["quy_Latn", "quz_Latn", "que_Latn"]

# Frases clinicas del medico (espanol) para el sentido espanol -> quechua.
# Tomadas del banco de frases de consulta de la tesis (Anexo 2).
FRASES_MEDICO = [
    "¿Qué lo trae a la consulta?",
    "¿Dónde le duele?",
    "¿Hace cuánto tiempo se siente mal?",
    "Tome esta pastilla cada ocho horas.",
    "Regrese en tres días si no mejora.",
]

LINEA = "=" * 74


def titulo(txt):
    print("\n" + LINEA)
    print(txt)
    print(LINEA)


def elegir_codigo_quechua(tokenizer):
    """Elige el codigo de quechua disponible en NLLB (prefiere quy_Latn)."""
    vocab = tokenizer.get_vocab()
    unk = tokenizer.unk_token_id
    def valido(code):
        tid = tokenizer.convert_tokens_to_ids(code)
        return tid is not None and tid != unk
    if LANG_FORZADO and valido(LANG_FORZADO):
        return LANG_FORZADO
    for cand in PREFERENCIA_QUECHUA:
        if cand in vocab and valido(cand):
            return cand
    qs = sorted([k for k in vocab if k.startswith("qu") and k.endswith("_Latn")])
    return qs[0] if qs else None


# ---------------------------------------------------------------------------
# [1] EL PUENTE: de donde viene el texto que se traduce
# ---------------------------------------------------------------------------
def leer_frases_quechua(n):
    """Toma n transcripciones en quechua del dataset (salida simulada del ASR)."""
    metas = list(DATA_DIR.rglob("metadata.csv"))
    if not metas:
        return []
    import pandas as pd
    df = pd.read_csv(metas[0])
    return [str(t) for t in df["text"].head(n).tolist()]


def parte1_puente(frases_quechua):
    titulo("[1/2]  PUENTE  el texto quechua del ASR (paso 1)  ->  entra al traductor")
    print("  En el sistema completo, el reconocedor de voz (demo_pipeline_mms.py)")
    print("  convierte la voz del paciente en TEXTO quechua. Ese texto es la ENTRADA")
    print("  del traductor. Aqui usamos transcripciones reales del dataset como ejemplo:\n")
    for t in frases_quechua:
        print(f"    - {t}")
    print("\n  Y en el otro sentido, el MEDICO habla en espanol (frases de consulta, Anexo 2).")


# ---------------------------------------------------------------------------
# [2] MODELO DE IA: NLLB traduce en ambos sentidos
# ---------------------------------------------------------------------------
def parte2_modelo(frases_quechua):
    titulo("[2/2]  MODELO DE IA  NLLB-200 (quechua NATIVO)  ->  traduccion bidireccional")

    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ModuleNotFoundError as e:
        print(f"  Falta una dependencia: {e}. Activa el venv e instala requirements.txt")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Cargando {MODEL_NAME} (esto NO entrena; solo carga el modelo ya hecho)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    quechua = elegir_codigo_quechua(tokenizer)
    if quechua is None:
        print("  [X] NLLB no expone un codigo de quechua. Revisa el modelo base.")
        return
    nota = "quechua Ayacucho (sureno, familia del cusqueno = objetivo de la tesis)"
    print(f"  Codigo de quechua activo: '{quechua}'  —  {nota}")
    print(f"  Modelo en {device.upper()}.  Traduciendo en ambos sentidos...\n")

    def traducir(texto, src, tgt):
        tokenizer.src_lang = src
        enc = tokenizer(texto, return_tensors="pt").to(device)
        bos = tokenizer.convert_tokens_to_ids(tgt)
        with torch.no_grad():
            out = model.generate(**enc, forced_bos_token_id=bos, max_new_tokens=96)
        return tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()

    # --- Sentido 1: lo que dice el PACIENTE (quechua -> espanol) ---
    print("  >> PACIENTE (quechua)  ->  el sistema lo pasa a ESPANOL para el medico:")
    for t in frases_quechua:
        es = traducir(t, quechua, ESPANOL)
        print(f"    QUE : {t}")
        print(f"    ES  : {es}\n")

    # --- Sentido 2: lo que dice el MEDICO (espanol -> quechua) ---
    print("  >> MEDICO (espanol)  ->  el sistema lo pasa a QUECHUA para el paciente:")
    for s in FRASES_MEDICO[:N_DEMO]:
        qu = traducir(s, ESPANOL, quechua)
        print(f"    ES  : {s}")
        print(f"    QUE : {qu}\n")


def main():
    print("DEMOSTRACION (paso 2: TRADUCCION)  —  espanol <-> quechua con NLLB-200")
    frases_quechua = leer_frases_quechua(N_DEMO)
    if not frases_quechua:
        print("\n  [!] No se encontro data/metadata.csv; se usan frases quechua de ejemplo.")
        frases_quechua = [
            "Allin kawsaypaq kusikuy ancha allinmi.",
            "Taytaykipiwan paqarin hamunki.",
            "Mañakuskayqi asnuta apapuy.",
        ][:N_DEMO]

    parte1_puente(frases_quechua)
    parte2_modelo(frases_quechua)

    titulo("CIERRE")
    print("  Modelo: Meta NLLB-200 (facebook/nllb-200-distilled-600M), quechua NATIVO.")
    print("  Traduce espanol <-> quechua SIN que entrenemos nada, 100% local en CPU.")
    print("  Limitacion: NLLB trae quechua de Ayacucho (quy); el objetivo clinico es el")
    print("  cusqueno (quz). La tesis (3_train_mt.py, GPU) AFINA NLLB sobre un corpus")
    print("  paralelo espanol-quechua de salud para acercarlo al dialecto y al dominio.")
    print(LINEA)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
