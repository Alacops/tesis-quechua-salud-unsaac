"""
build_parallel.py — Construye el corpus paralelo es-qu para 3_train_mt.py.

Destraba el traductor (la pieza critica de la tesis), que no puede entrenar sin
data/parallel_es_qu.csv. Descarga datos publicos quechua-espanol y los fusiona
con tu corpus clinico propio (si existe).

Fuentes (todas de acceso abierto y citables en la tesis):
  - AmericasNLP 2021 (quy-spa): ~125k pares de JW300 + dev + diccionario.
    github.com/AmericasNLP/americasnlp2021/tree/main/data/quechua-spanish
    OJO: quy = quechua de Ayacucho (hermano del cusqueno quz). Da VOLUMEN y
    cobertura general; el dominio es religioso (JW300), no clinico.
  - Tu corpus clinico quz (data/clinico_es_qu.csv, columnas es,qu) si lo tienes:
    es el APORTE de la tesis y se anade al final con prioridad de dominio.
  - FLORES+ (opcional, --flores): benchmark estandar para reportar un BLEU
    comparable con la literatura. Es 'gated' en Hugging Face (requiere login).

Salida:
  data/parallel_es_qu.csv        (columnas: es,qu)  -> lo lee 3_train_mt.py
  data/flores_eval_es_qu.csv     (solo con --flores) benchmark de evaluacion

Uso:
  python3 build_parallel.py                 # AmericasNLP + clinico propio
  python3 build_parallel.py --max 40000     # limita el volumen (acelera pruebas)
  python3 build_parallel.py --flores        # ademas descarga FLORES+ (login HF)
  python3 build_parallel.py --no-dict       # excluye el diccionario (frases solo)
"""

import argparse
import sys
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

RAW_BASE = ("https://raw.githubusercontent.com/AmericasNLP/americasnlp2021/"
            "main/data/quechua-spanish")
# Pares (archivo_es, archivo_qu) a descargar y concatenar.
FUENTES_FRASES = [("train.es", "train.quy"), ("dev.es", "dev.quy")]
FUENTE_DICT = ("dict.es", "dict.quy")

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
    ap.add_argument("--flores", action="store_true", help="ademas baja FLORES+ (benchmark)")
    args = ap.parse_args()

    import pandas as pd
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Construyendo corpus paralelo es-qu (AmericasNLP 2021) ...")
    pares = []
    for es_file, qu_file in FUENTES_FRASES:
        pares += pares_desde(es_file, qu_file)
    if not args.no_dict:
        pares += pares_desde(*FUENTE_DICT)

    # El corpus clinico propio va al FINAL: tras deduplicar, sus pares de dominio
    # quedan representados y marcan la prioridad clinica de la tesis.
    pares += cargar_clinico()

    pares = limpiar(pares)
    if args.max > 0 and len(pares) > args.max:
        # Mantiene el final (donde esta lo clinico) y recorta del bloque general.
        clinicos = cargar_clinico()
        n_clin = len(limpiar(clinicos))
        generales = pares[:-n_clin] if n_clin else pares
        pares = generales[: max(0, args.max - n_clin)] + (pares[-n_clin:] if n_clin else [])

    destino = DATA_DIR / "parallel_es_qu.csv"
    pd.DataFrame(pares, columns=["es", "qu"]).to_csv(destino, index=False)
    print(f"\nListo: {len(pares)} pares -> {destino.relative_to(PROJECT_DIR)}")
    print("Ahora puedes entrenar el traductor:  python3 3_train_mt.py")

    if args.flores:
        descargar_flores()


if __name__ == "__main__":
    main()
