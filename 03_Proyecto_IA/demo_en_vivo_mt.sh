#!/usr/bin/env bash
# ===========================================================================
# demo_en_vivo_mt.sh  —  Demostracion LOCAL del paso 2 (traduccion) de 5 min.
#
#   NLLB-200 (facebook/nllb-200-distilled-600M) traduce espanol <-> quechua con
#   quechua sur NATIVO (quy_Latn). Esta demo NO entrena: traduce en ambos
#   sentidos en CPU, 100% local, mostrando la pieza [2] del pipeline de la tesis.
#
#   PARTE 0: verificacion previa (preflight) -> aborta si falta algo critico.
#   PARTE 1: el texto quechua del ASR -> NLLB traduce bidireccional.
#
# Uso (dentro de 03_Proyecto_IA/):
#     bash demo_en_vivo_mt.sh
#     N_DEMO=4 bash demo_en_vivo_mt.sh      # mas ejemplos por sentido
# ===========================================================================
cd "$(dirname "$0")"

if [ -f venv_alumno/bin/activate ]; then
  source venv_alumno/bin/activate
elif [ -f venv/bin/activate ]; then
  source venv/bin/activate
fi

echo
echo "########################################################################"
echo "#  PARTE 0  —  Verificacion previa del entorno (preflight MT)          #"
echo "########################################################################"
if ! python3 preflight_demo_mt.py; then
  echo
  echo "  [ABORTADO] La verificacion previa encontro un problema critico."
  echo "  Si NLLB no esta descargado, hazlo ANTES de la clase (~2.4 GB; el comando"
  echo "  exacto aparece arriba). No se descarga en vivo."
  exit 1
fi

echo
echo "########################################################################"
echo "#  PARTE 1  —  Texto quechua (del ASR)  ->  NLLB traduce  <->  espanol  #"
echo "########################################################################"
python3 demo_pipeline_mt.py

echo
echo "========================================================================"
echo "  Demostracion del paso 2 completada — 100% local en CPU (WSL local)."
echo "========================================================================"
