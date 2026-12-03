#!/usr/bin/env bash
# ===========================================================================
# demo_en_vivo_tts.sh  —  Demostracion LOCAL del paso 3 (voz) de 5 minutos.
#
#   MMS-TTS (facebook/mms-tts-quz) sintetiza VOZ en quechua Cusco-Collao (quz),
#   el dialecto objetivo de la tesis. Esta demo NO entrena: convierte texto
#   quechua en archivos .wav en CPU, 100% local, cerrando el pipeline ASR->MT->TTS.
#
#   PARTE 0: verificacion previa (preflight) -> aborta si falta algo critico.
#   PARTE 1: el texto quechua del traductor -> MMS-TTS genera voz (.wav).
#
# Uso (dentro de 03_Proyecto_IA/):
#     bash demo_en_vivo_tts.sh
#     N_DEMO=4 bash demo_en_vivo_tts.sh      # mas frases
# ===========================================================================
cd "$(dirname "$0")"

if [ -f venv_alumno/bin/activate ]; then
  source venv_alumno/bin/activate
elif [ -f venv/bin/activate ]; then
  source venv/bin/activate
fi

echo
echo "########################################################################"
echo "#  PARTE 0  —  Verificacion previa del entorno (preflight TTS)         #"
echo "########################################################################"
if ! python3 preflight_demo_tts.py; then
  echo
  echo "  [ABORTADO] La verificacion previa encontro un problema critico."
  echo "  Si MMS-TTS no esta descargado, hazlo ANTES de la clase (el comando exacto"
  echo "  aparece arriba). No se descarga en vivo."
  exit 1
fi

echo
echo "########################################################################"
echo "#  PARTE 1  —  Texto quechua (del traductor)  ->  MMS-TTS genera VOZ    #"
echo "########################################################################"
python3 demo_pipeline_tts.py

echo
echo "========================================================================"
echo "  Demostracion del paso 3 completada — pipeline de 3 pasos CERRADO."
echo "  Los audios .wav estan en outputs_tts/ (reprodúcelos para oir la voz)."
echo "========================================================================"
