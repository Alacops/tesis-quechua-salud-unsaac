"""
build_parallel.py — Construye el corpus paralelo es-qu para 3_train_mt.py.

Destraba el traductor (la pieza critica de la tesis), que no puede entrenar sin
data/parallel_es_qu.csv. Descarga datos publicos quechua-espanol y los fusiona
con tu corpus clinico propio (si existe).

Fuentes (todas de AmericasNLP 2023, acceso abierto y citables en la tesis):
  github.com/AmericasNLP/americasnlp2023/tree/main/data/quechua-spanish
  - QUY (Ayacucho): train.quy (JW300, ~125k) + Minedu (gobierno, ~0.6k) +
    diccionario (~9.6k). Da VOLUMEN general; dominio religioso/educativo, no clinico.
  - QUZ (Cusco Collao): jw300.es-quz (~136k). Es la VARIEDAD objetivo de la tesis
    (Cusco) -> adaptacion DIALECTAL, la palanca del aporte. Se excluye con --no-cusco
    para la ablacion (comparar quy-solo vs quy+quz).
  - Tu corpus clinico quz (data/clinico_es_qu.csv, columnas es,qu) si lo tienes:
    es el APORTE de dominio de la tesis y se anade al final con prioridad.
  - FLORES+ (opcional, --flores): benchmark estandar para reportar un BLEU
    comparable con la literatura. Es 'gated' en Hugging Face (requiere login).

Salida:
  data/parallel_es_qu.csv        (columnas: es,qu)  -> lo lee 3_train_mt.py
  data/flores_eval_es_qu.csv     (solo con --flores) benchmark de evaluacion

Uso:
  python3 build_parallel.py                 # quy + quz (Cusco) + clinico propio (~271k)
  python3 build_parallel.py --no-cusco      # SOLO quy (baseline de la ablacion dialectal)
  python3 build_parallel.py --max 150000    # limita el volumen (preserva quz + clinico)
  python3 build_parallel.py --flores        # ademas descarga FLORES+ (login HF)
  python3 build_parallel.py --no-dict       # excluye el diccionario (frases solo)
"""

import argparse
import sys
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

RAW_BASE = ("https://raw.githubusercontent.com/AmericasNLP/americasnlp2023/"
            "main/data/quechua-spanish")
# QUY (Ayacucho): dominio general (religioso/educativo). Da VOLUMEN y cobertura.
FUENTES_QUY = [
    ("train.es", "train.quy"),                              # JW300 es-quy (~125k)
    ("parallel_data/es-quy/minedu.quy-es.es",
     "parallel_data/es-quy/minedu.quy-es.quy"),             # Minedu Peru (~0.6k, gobierno)
]
FUENTE_DICT = ("dict.es", "dict.quy")                       # diccionario quy (~9.6k)
# QUZ (Cusco Collao): la VARIEDAD objetivo de la tesis -> adaptacion DIALECTAL (aporte).
FUENTES_QUZ = [
    ("parallel_data/es-quz/jw300.es-quz.es",
     "parallel_data/es-quz/jw300.es-quz.quz"),              # JW300 es-quz Cusco (~136k)
]

CLINICO_LOCAL = DATA_DIR / "clinico_es_qu.csv"  # tu aporte (opcional)


def descargar_lineas(nombre):
    """Descarga un archivo de texto del repo AmericasNLP y devuelve sus lineas."""
    url = f"{RAW_BASE}/{nombre}"
    print(f"  bajando {nombre} ...", flush=True)
    with urllib.request.urlopen(url, timeout=60) as r:
        texto = r.read().decode("utf-8")
    # Conserva TODAS las lineas (incluidas vacias) para no desalinear los pares.
    return texto.splitlines()


def pares_desde(nombre_es, nombre_qu):
    """Descarga un par de archivos alineados linea a linea y devuelve [(es, qu), ...]."""
    ls_es = descargar_lineas(nombre_es)
    ls_qu = descargar_lineas(nombre_qu)
    if len(ls_es) != len(ls_qu):
        print(f"  AVISO: {nombre_es} ({len(ls_es)}) y {nombre_qu} ({len(ls_qu)}) "
              "no tienen el mismo numero de lineas; se trunca al minimo.")
    n = min(len(ls_es), len(ls_qu))
    return [(ls_es[i].strip(), ls_qu[i].strip()) for i in range(n)]


def limpiar(pares):
    """Quita pares vacios, con una sola lengua o absurdamente largos; deduplica."""
    vistos = set()
    salida = []
    for es, qu in pares:
        if not es or not qu:
            continue
        # Descarta pares con longitudes muy dispares (probable desalineacion).
        if max(len(es), len(qu)) > 400:
            continue
        clave = (es, qu)
        if clave in vistos:
            continue
        vistos.add(clave)
        salida.append((es, qu))
    return salida


def cargar_clinico():
    """Carga tu corpus clinico propio si existe (data/clinico_es_qu.csv, cols es,qu)."""
    if not CLINICO_LOCAL.exists():
        return []
    import pandas as pd
    df = pd.read_csv(CLINICO_LOCAL)
    if not {"es", "qu"}.issubset(df.columns):
        print(f"  AVISO: {CLINICO_LOCAL.name} no tiene columnas es,qu; se ignora.")
        return []
    df = df[["es", "qu"]].dropna()
    print(f"  corpus clinico propio: {len(df)} pares (aporte de la tesis)")
    return list(df.itertuples(index=False, name=None))


def descargar_flores():
    """Descarga FLORES+ (quy_Latn / spa_Latn) como benchmark de evaluacion.

    Es 'gated' en Hugging Face: antes hay que aceptar las condiciones en
    huggingface.co/datasets/openlanguagedata/flores_plus y hacer login:
        huggingface-cli login
    """
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("ERROR: falta 'datasets'. Instala: pip install datasets")
    import pandas as pd

    print("Descargando FLORES+ (dev) para benchmark es<->qu ...")
    try:
        es = load_dataset("openlanguagedata/flores_plus", "spa_Latn", split="dev")
        qu = load_dataset("openlanguagedata/flores_plus", "quy_Latn", split="dev")
    except Exception as e:
        sys.exit(
            "No se pudo descargar FLORES+ (es un dataset 'gated').\n"
            f"  Detalle: {e}\n"
            "  1) Acepta las condiciones: "
            "https://huggingface.co/datasets/openlanguagedata/flores_plus\n"
            "  2) Autentícate:  huggingface-cli login\n"
        )
    # FLORES+ esta alineado por indice (misma frase en cada idioma).
    pares = list(zip([r["text"] for r in es], [r["text"] for r in qu]))
    pares = limpiar(pares)
    destino = DATA_DIR / "flores_eval_es_qu.csv"
    pd.DataFrame(pares, columns=["es", "qu"]).to_csv(destino, index=False)
    print(f"  FLORES+ guardado: {len(pares)} pares -> {destino.relative_to(PROJECT_DIR)}")


def main():
    ap = argparse.ArgumentParser(description="Construye data/parallel_es_qu.csv")
    ap.add_argument("--max", type=int, default=0, help="tope de pares (0 = todos)")
    ap.add_argument("--no-dict", action="store_true", help="excluye el diccionario")
    ap.add_argument("--no-cusco", action="store_true",
                    help="excluye los datos en quz (Cusco): corpus SOLO quy, baseline de la ablacion")
    ap.add_argument("--flores", action="store_true", help="ademas baja FLORES+ (benchmark)")
    args = ap.parse_args()

    import pandas as pd
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Construyendo corpus paralelo es-qu (AmericasNLP 2023) ...")

    # --- QUY (Ayacucho, dominio general) ---
    pares_quy = []
    for es_file, qu_file in FUENTES_QUY:
        pares_quy += pares_desde(es_file, qu_file)
    if not args.no_dict:
        pares_quy += pares_desde(*FUENTE_DICT)
    pares_quy = limpiar(pares_quy)

    # --- QUZ (Cusco): adaptacion DIALECTAL, el aporte (se omite con --no-cusco) ---
    pares_quz = []
    if not args.no_cusco:
        for es_file, qu_file in FUENTES_QUZ:
            pares_quz += pares_desde(es_file, qu_file)
        pares_quz = limpiar(pares_quz)

    # --- Clinico propio (aporte de dominio), prioridad maxima ---
    clinicos = limpiar(cargar_clinico())

    # Orden: quy general -> quz Cusco -> clinico. El dedup global conserva la 1a aparicion.
    pares = limpiar(pares_quy + pares_quz + clinicos)

    if args.max > 0 and len(pares) > args.max:
        # quz + clinico NUNCA se recortan (son el aporte); se trima solo el bloque quy general.
        prioritario = limpiar(pares_quz + clinicos)
        prio_set = set(prioritario)
        quy_general = [p for p in pares_quy if p not in prio_set]
        cupo_quy = max(0, args.max - len(prioritario))
        pares = limpiar(quy_general[:cupo_quy] + prioritario)

    destino = DATA_DIR / "parallel_es_qu.csv"
    pd.DataFrame(pares, columns=["es", "qu"]).to_csv(destino, index=False)
    print(f"\nListo: {len(pares)} pares (deduplicados) -> {destino.relative_to(PROJECT_DIR)}")
    print(f"  quy (Ayacucho, general): {len(pares_quy)}")
    print(f"  quz (Cusco, dialectal):  {len(pares_quz)}"
          f"{'   [EXCLUIDO por --no-cusco]' if args.no_cusco else ''}")
    print(f"  clinico propio (aporte): {len(clinicos)}")
    print("Ahora puedes entrenar el traductor:  python3 3_train_mt.py")

    if args.flores:
        descargar_flores()


if __name__ == "__main__":
    main()
