#!/usr/bin/env bash
# ===========================================================================
# demo_en_vivo_mms.sh  —  Demostracion LOCAL (v2, MMS) de 5 minutos.
#
#   MMS (facebook/mms-1b-all) trae un adaptador de quechua ENTRENADO POR META.
#   Esta demo NO entrena: activa ese adaptador y TRANSCRIBE audios del dataset,
#   mostrando que MMS conoce el quechua de forma nativa (a diferencia de Whisper,
#   que en la demo v1 usa el token de espanol como proxy).
#
#   PARTE 0: verificacion previa (preflight) -> aborta si falta algo critico.
#   PARTE 1: dataset limpio -> puente -> MMS transcribe en vivo (CPU, 100% local).
#
# Uso (dentro de 03_Proyecto_IA/):
#     bash demo_en_vivo_mms.sh
#     N_DEMO=5 bash demo_en_vivo_mms.sh      # transcribe 5 audios
#     MMS_LANG=quz bash demo_en_vivo_mms.sh  # forzar un adaptador concreto
# ===========================================================================
cd "$(dirname "$0")"

if [ -f venv_alumno/bin/activate ]; then
  source venv_alumno/bin/activate
elif [ -f venv/bin/activate ]; then
  source venv/bin/activate
fi

echo
echo "########################################################################"
echo "#  PARTE 0  —  Verificacion previa del entorno (preflight MMS)         #"
echo "########################################################################"
if ! python3 preflight_demo_mms.py; then
  echo
  echo "  [ABORTADO] La verificacion previa encontro un problema critico."
  echo "  Si el problema es que MMS no esta descargado, hazlo ANTES de la clase"
  echo "  (son ~3.9 GB; el comando exacto aparece arriba). No se descarga en vivo."
  exit 1
fi

echo
echo "########################################################################"
echo "#  PARTE 1  —  Dataset limpio -> MMS (quechua nativo) -> TRANSCRIBE     #"
echo "########################################################################"
python3 demo_pipeline_mms.py

echo
echo "========================================================================"
echo "  Demostracion v2 completada — 100% local en CPU (WSL en esta laptop)."
echo "========================================================================"
