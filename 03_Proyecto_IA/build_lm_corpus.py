"""
build_lm_corpus.py — Arma el corpus de texto para el modelo de lenguaje (KenLM) del ASR.

Junta en un solo archivo de frases (una por linea), normalizadas y deduplicadas:
  - TRANSCRIPCIONES de TRAIN del corpus de audio (qxp, Puno)  -> data/metadata.csv
  - (opcional) texto quechua EXTERNO de AmericasNLP (quy, Ayacucho) -> data/parallel_es_qu.csv

Cuanto mas texto quechua, mejor el n-grama y mas baja el WER al decodificar. El quy
no tiene glotalizacion como el qxp/quz, pero comparte gran parte del lexico y la
morfologia: aporta cobertura general de palabras y secuencias. NUNCA se incluye el
TEST (se evita la fuga). La normalizacion es la misma que 2_train_mms.py (minusculas,
sin puntuacion, conserva el apostrofo glotal).

Salida: data/corpus_lm.txt

Variables de entorno:
  INCLUIR_EXTERNO  1 = añade el quechua de parallel_es_qu.csv (def. 1); 0 = solo train.
  MIN_PALABRAS     descarta frases con menos de N palabras (def. 1).
  OUT              nombre del archivo de salida (def. corpus_lm.txt).
"""

import os
import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

INCLUIR_EXTERNO = os.environ.get("INCLUIR_EXTERNO", "1") == "1"
MIN_PALABRAS = int(os.environ.get("MIN_PALABRAS", "1"))
OUT = os.environ.get("OUT", "corpus_lm.txt")

CHARS_A_IGNORAR = r"[\,\?\.\!\-\;\:\"\“\”\%\‘\”\�\(\)\¿\¡]"


def normalizar_texto(texto):
    texto = str(texto).lower()
    texto = re.sub(CHARS_A_IGNORAR, "", texto)
    return re.sub(r"\s+", " ", texto).strip()


def main():
    import pandas as pd

    frases = []

    # 1) Transcripciones de TRAIN (qxp) — el dominio exacto del ASR.
    tr = DATA_DIR / "metadata.csv"
    if tr.exists():
        df = pd.read_csv(tr)
        frases += [normalizar_texto(t) for t in df["text"].tolist()]
        print(f"train qxp: {len(df)} frases")
    else:
        print("AVISO: no hay data/metadata.csv (genera el train con build_asr_metadata.py).")

    # 2) Texto EXTERNO quy (AmericasNLP) desde parallel_es_qu.csv (columna 'qu').
    if INCLUIR_EXTERNO:
        par = DATA_DIR / "parallel_es_qu.csv"
        if par.exists():
            dfp = pd.read_csv(par)
            col = "qu" if "qu" in dfp.columns else dfp.columns[-1]
            frases += [normalizar_texto(t) for t in dfp[col].tolist()]
            print(f"externo quy: {len(dfp)} frases (columna '{col}')")
        else:
            print("AVISO: no hay data/parallel_es_qu.csv; corre build_parallel.py "
                  "para el texto externo (o usa INCLUIR_EXTERNO=0).")

    # Filtra vacias/cortas y deduplica conservando el orden.
    vistas = set()
    salida = []
    for f in frases:
        if f and len(f.split()) >= MIN_PALABRAS and f not in vistas:
            vistas.add(f)
            salida.append(f)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    destino = DATA_DIR / OUT
    destino.write_text("\n".join(salida) + "\n", encoding="utf-8")
    print(f"\nCorpus LM: {len(salida)} frases unicas (de {len(frases)} totales) "
          f"-> {destino.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
