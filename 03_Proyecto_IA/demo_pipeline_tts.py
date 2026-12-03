"""
demo_pipeline_tts.py — Demostracion (paso 3 del pipeline): SINTESIS DE VOZ (TTS).

Pieza [3] y ULTIMA del pipeline de la tesis (ASR -> MT -> TTS):

    [1] ASR   voz quechua  -> texto quechua      (demo_pipeline_mms.py)
    [2] MT    texto        <-> texto             (demo_pipeline_mt.py)
    [3] TTS   texto quechua -> VOZ quechua         (ESTE script)   <--

Esta demo cubre la pieza [3]: convertir el TEXTO en quechua (lo que produjo el
traductor) en VOZ, para que el paciente la ESCUCHE. Igual que MMS para el habla
y NLLB para la traduccion, Meta publico **MMS-TTS**, un sintetizador con quechua
nativo. Y aqui hay un plus: trae **`quz` (Cusco-Collao), el dialecto EXACTO de la
tesis**. Sintetiza SIN que entrenemos nada, 100% local en CPU.

Genera archivos .wav en ./outputs_tts/ (uno por frase) y reporta ruta/duracion.

Uso (dentro del venv con torch/transformers/soundfile):
    python3 demo_pipeline_tts.py
    N_DEMO=4 python3 demo_pipeline_tts.py          # mas frases
    TTS_MODEL=facebook/mms-tts-quz python3 demo_pipeline_tts.py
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
OUT_DIR = PROJECT_DIR / "outputs_tts"

MODEL_NAME = os.environ.get("TTS_MODEL", "facebook/mms-tts-quz")  # quz = Cusco (tesis)
N_DEMO = int(os.environ.get("N_DEMO", "3"))

LINEA = "=" * 74


def titulo(txt):
    print("\n" + LINEA)
    print(txt)
    print(LINEA)


def leer_frases_quechua(n):
    """Toma n textos en quechua del dataset (representan la salida del traductor)."""
    metas = list(DATA_DIR.rglob("metadata.csv"))
    if not metas:
        return []
    import pandas as pd
    df = pd.read_csv(metas[0])
    return [str(t) for t in df["text"].head(n).tolist()]


# ---------------------------------------------------------------------------
# [1] EL PUENTE: el texto quechua del traductor entra al sintetizador
# ---------------------------------------------------------------------------
def parte1_puente(frases):
    titulo("[1/2]  PUENTE  el texto quechua (del traductor, paso 2)  ->  entra al TTS")
    print("  En el sistema completo, el traductor (demo_pipeline_mt.py) entrega TEXTO")
    print("  en quechua. El sintetizador lo convierte en VOZ para que el paciente la")
    print("  ESCUCHE. Aqui usamos textos reales en quechua como entrada:\n")
    for t in frases:
        print(f"    - {t}")


# ---------------------------------------------------------------------------
# [2] MODELO DE IA: MMS-TTS sintetiza voz quechua
# ---------------------------------------------------------------------------
def parte2_modelo(frases):
    titulo("[2/2]  MODELO DE IA  MMS-TTS (quechua NATIVO)  ->  texto a VOZ (.wav)")

    try:
        import torch
        import soundfile as sf
        from transformers import AutoTokenizer, VitsModel
    except ModuleNotFoundError as e:
        print(f"  Falta una dependencia: {e}. Activa el venv e instala requirements.txt")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Cargando {MODEL_NAME} (esto NO entrena; solo carga el modelo ya hecho)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = VitsModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    sr = model.config.sampling_rate

    dialecto = "Cusco-Collao (quz) = dialecto objetivo de la tesis" if MODEL_NAME.endswith("quz") \
        else "quechua sur nativo"
    print(f"  Voz quechua nativa: {dialecto}")
    print(f"  Modelo en {device.upper()}.  Sintetizando {len(frases)} frases ({sr} Hz)...\n")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for i, texto in enumerate(frases, 1):
        inp = tokenizer(texto, return_tensors="pt").to(device)
        with torch.no_grad():
            wav = model(**inp).waveform[0].cpu().numpy()
        destino = OUT_DIR / f"tts_{i:02d}.wav"
        sf.write(str(destino), wav, sr)
        dur = len(wav) / sr
        print(f"  Frase {i}: {texto}")
        print(f"    -> {destino.relative_to(PROJECT_DIR)}   ({dur:.2f} s, {sr} Hz, voz quechua)\n")

    print(f"  {len(frases)} audios generados en {OUT_DIR.relative_to(PROJECT_DIR)}/")
    print("  Reprodúcelos para OIR la voz quechua sintetizada (p. ej. con un reproductor,")
    print("  o en Windows abre la carpeta outputs_tts y haz doble clic en los .wav).")


def main():
    print("DEMOSTRACION (paso 3: SINTESIS DE VOZ)  —  texto quechua -> VOZ con MMS-TTS")
    frases = leer_frases_quechua(N_DEMO)
    if not frases:
        print("\n  [!] No se encontro data/metadata.csv; se usan frases quechua de ejemplo.")
        frases = [
            "Allin p'unchay, imaynallan kashanki.",
            "Maypin nanasunki.",
            "Kay hampita ujyay.",
        ][:N_DEMO]

    parte1_puente(frases)
    parte2_modelo(frases)

    titulo("CIERRE  —  pipeline de 3 pasos COMPLETO")
    print("  [1] ASR (MMS)   voz quechua   -> texto   |  [2] MT (NLLB) texto <-> texto")
    print("  [3] TTS (MMS-TTS) texto quechua -> VOZ    <-- cerrado hoy")
    print("  MMS-TTS trae quechua NATIVO, ademas 'quz' (Cusco) = dialecto de la tesis.")
    print("  Sintetiza sin que entrenemos nada, 100% local en CPU. La tesis (4_train_tts.py,")
    print("  GPU) AFINA la voz sobre el MISMO dataset del ASR (audio + texto en quechua).")
    print(LINEA)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
