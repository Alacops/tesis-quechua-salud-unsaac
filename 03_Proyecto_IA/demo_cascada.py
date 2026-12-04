"""
demo_cascada.py — Pipeline COMPLETO en cascada (ASR -> MT -> TTS), end-to-end.

Demuestra el sistema de la tesis de principio a fin, en una sola corrida:

    AUDIO en quechua (paciente)
        -> [1] ASR  (MMS)      -> texto en quechua
        -> [2] MT   (NLLB)     -> texto en espanol
        -> [3] TTS  (MMS-TTS)  -> AUDIO en espanol (para el medico)

Es el sentido PACIENTE -> MEDICO: el paciente habla quechua y el medico lo
ESCUCHA en espanol. En la demo se OYE la entrada (quechua) y la salida (espanol).

Para cuidar la memoria (laptop ~9-10 GB RAM), carga cada modelo, lo usa y lo
LIBERA antes del siguiente. Todo en CPU, 100% local (sin nube: clave en salud).

Uso (dentro del venv):
    python3 demo_cascada.py                 # procesa 1 audio del dataset
    N_DEMO=2 python3 demo_cascada.py         # procesa 2 audios
    python3 demo_cascada.py --reproducir     # ademas REPRODUCE entrada y salida
    AUDIO_IDX=5 python3 demo_cascada.py      # empieza en el audio #5 del dataset

Los audios de salida en espanol se guardan en ./outputs_tts/.
"""

import gc
import os
import subprocess
import sys
import warnings
from pathlib import Path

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

ASR_MODEL = os.environ.get("ASR_MODEL", "facebook/mms-1b-all")
ASR_LANG = os.environ.get("ASR_LANG", "quz")          # quechua Cusco (ASR)
MT_MODEL = os.environ.get("MT_MODEL", "facebook/nllb-200-distilled-600M")
MT_QUECHUA = os.environ.get("MT_QUECHUA", "quy_Latn")  # unico quechua en NLLB
MT_ESPANOL = "spa_Latn"
TTS_MODEL = os.environ.get("TTS_MODEL", "facebook/mms-tts-spa")  # VOZ de salida (espanol)

SAMPLING_RATE = 16000
N_DEMO = int(os.environ.get("N_DEMO", "1"))
AUDIO_IDX = int(os.environ.get("AUDIO_IDX", "0"))
# CSV de la demo. Por defecto usa data/demo_salud.csv (frases del dominio CLINICO:
# triaje, sintomas, indicaciones); si no existe, cae al metadata.csv general del
# dataset. Se puede forzar otro CSV con la variable de entorno META_CSV.
META_CSV = os.environ.get("META_CSV", "")
REPRODUCIR = "--reproducir" in sys.argv

LINEA = "=" * 74


def liberar(*objs):
    """Libera modelos de memoria entre etapas (importante en laptop con poca RAM)."""
    import torch
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def reproducir_wav(ruta):
    """Reproduce un .wav a traves del audio de Windows (desde WSL)."""
    if not REPRODUCIR:
        return
    try:
        win = subprocess.check_output(["wslpath", "-w", str(ruta)]).decode().strip()
        print(f"      (reproduciendo {Path(ruta).name} ...)")
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-c",
             f"(New-Object Media.SoundPlayer '{win}').PlaySync()"],
            check=False,
        )
    except Exception as e:
        print(f"      (no se pudo reproducir automaticamente: {e}; abre el .wav a mano)")


def cargar_ejemplos(n, inicio):
    """Toma n filas (audio, texto de referencia) del dataset."""
    import pandas as pd
    if META_CSV:
        meta = Path(META_CSV)
        if not meta.is_absolute():
            meta = PROJECT_DIR / META_CSV
        if not meta.exists():
            return [], None
    else:
        salud = DATA_DIR / "demo_salud.csv"
        if salud.exists():
            meta = salud          # demo clinica por defecto
        else:
            metas = list(DATA_DIR.rglob("metadata.csv"))
            if not metas:
                return [], None
            meta = metas[0]
    base = meta.parent
    df = pd.read_csv(meta).iloc[inicio:inicio + n]
    filas = []
    for _, r in df.iterrows():
        filas.append({
            "wav": str((base / r["audio_path"]).resolve()),
            "nombre": Path(r["audio_path"]).name,
            "ref": str(r["text"]),
        })
    return filas, base


# ---------------------------------------------------------------------------
# [1] ASR: audio quechua -> texto quechua
# ---------------------------------------------------------------------------
def etapa_asr(ejemplos):
    import librosa
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    print(f"  Cargando ASR {ASR_MODEL} (adaptador '{ASR_LANG}')...")
    processor = AutoProcessor.from_pretrained(ASR_MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(ASR_MODEL)
    processor.tokenizer.set_target_lang(ASR_LANG)
    model.load_adapter(ASR_LANG)
    model.eval()

    for e in ejemplos:
        array, _ = librosa.load(e["wav"], sr=SAMPLING_RATE, mono=True)
        inputs = processor(array, sampling_rate=SAMPLING_RATE, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
        ids = torch.argmax(logits, dim=-1)
        e["quechua"] = processor.batch_decode(ids)[0].strip()
        e["dur"] = len(array) / SAMPLING_RATE
    liberar(model, processor)


# ---------------------------------------------------------------------------
# [2] MT: texto quechua -> texto espanol
# ---------------------------------------------------------------------------
def etapa_mt(ejemplos):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    print(f"  Cargando MT {MT_MODEL} ({MT_QUECHUA} -> {MT_ESPANOL})...")
    tokenizer = AutoTokenizer.from_pretrained(MT_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(MT_MODEL)
    model.eval()
    bos_es = tokenizer.convert_tokens_to_ids(MT_ESPANOL)

    from es_peru import aperuanizar  # normaliza peninsular (Espana) -> Peru

    for e in ejemplos:
        tokenizer.src_lang = MT_QUECHUA
        enc = tokenizer(e["quechua"], return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**enc, forced_bos_token_id=bos_es, max_new_tokens=96)
        crudo = tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()
        # NLLB tiende al espanol de Espana; lo ajustamos al del Peru antes del TTS.
        e["espanol_crudo"] = crudo
        e["espanol"] = aperuanizar(crudo)
    liberar(model, tokenizer)


# ---------------------------------------------------------------------------
# [3] TTS: texto espanol -> audio espanol
# ---------------------------------------------------------------------------
def etapa_tts(ejemplos):
    import soundfile as sf
    import torch
    from transformers import AutoTokenizer, VitsModel

    print(f"  Cargando TTS {TTS_MODEL} (voz de salida: espanol)...")
    tokenizer = AutoTokenizer.from_pretrained(TTS_MODEL)
    model = VitsModel.from_pretrained(TTS_MODEL)
    model.eval()
    sr = model.config.sampling_rate
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for i, e in enumerate(ejemplos, 1 + AUDIO_IDX):
        inp = tokenizer(e["espanol"], return_tensors="pt")
        with torch.no_grad():
            wav = model(**inp).waveform[0].cpu().numpy()
        destino = OUT_DIR / f"cascada_{i:02d}_salida_es.wav"
        sf.write(str(destino), wav, sr)
        e["salida_wav"] = destino
        e["salida_dur"] = len(wav) / sr
    liberar(model, tokenizer)


def main():
    print("DEMOSTRACION EN CASCADA  —  pipeline COMPLETO  ASR -> MT -> TTS")
    print("Sentido: PACIENTE (habla quechua)  ->  MEDICO (escucha en espanol)")
    ejemplos, _ = cargar_ejemplos(N_DEMO, AUDIO_IDX)
    if not ejemplos:
        print("\n  [X] No se encontro data/metadata.csv con audios. Ejecuta: python3 1_setup_data.py")
        sys.exit(1)

    print("\n" + LINEA + "\n[1/3] ASR  audio quechua -> texto quechua\n" + LINEA)
    etapa_asr(ejemplos)
    print("\n" + LINEA + "\n[2/3] MT   texto quechua -> texto espanol\n" + LINEA)
    etapa_mt(ejemplos)
    print("\n" + LINEA + "\n[3/3] TTS  texto espanol -> AUDIO espanol\n" + LINEA)
    etapa_tts(ejemplos)

    # ----- Resultado de la cascada -----
    print("\n" + LINEA + "\nRESULTADO DE LA CASCADA (end-to-end)\n" + LINEA)
    for e in ejemplos:
        print(f"\n  ENTRADA  audio quechua : {e['nombre']}  ({e['dur']:.1f}s)")
        reproducir_wav(e["wav"])                                  # se OYE la entrada
        print(f"    [1] ASR  (texto quechua) : {e['quechua']}")
        if e.get("espanol_crudo") and e["espanol_crudo"] != e["espanol"]:
            print(f"    [2] MT   (crudo, Espana) : {e['espanol_crudo']}")
            print(f"        ajustado al Peru     : {e['espanol']}")
        else:
            print(f"    [2] MT   (texto espanol) : {e['espanol']}")
        print(f"    [3] TTS  (audio espanol) : {e['salida_wav'].relative_to(PROJECT_DIR)}"
              f"  ({e['salida_dur']:.1f}s)")
        reproducir_wav(e["salida_wav"])                           # se OYE la salida
        print(f"    (referencia humana quechua: {e['ref']})")

    print("\n" + LINEA)
    print("  Cadena completa: VOZ quechua -> texto -> traduccion -> VOZ espanol, 100% local.")
    print("  Sin --reproducir, abre los .wav de outputs_tts/ para oir entrada y salida.")
    print(LINEA)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
