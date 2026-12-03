#!/usr/bin/env bash
# ===========================================================================
# demo_en_vivo.sh  —  Demostracion LOCAL de 5 minutos para el docente.
#
#   PARTE 1: prueba que el modelo ENTRENA en esta maquina (unos pasos en vivo).
#            Se guarda en ./outputs_demo/ para NO tocar el modelo final.
#   PARTE 2: muestra DATASET LIMPIO -> puente -> el modelo entrenado TRANSCRIBE.
#
# BLINDAJE: la PARTE 2 (lo que el docente pide ver) se ejecuta SIEMPRE, aunque
# el mini-entrenamiento de la PARTE 1 falle. Asi un imprevisto en el
# entrenamiento en vivo no tumba la demostracion del pipeline ya entrenado.
#
# Uso (dentro de 03_Proyecto_IA/):
#     bash demo_en_vivo.sh            # con mini-entrenamiento en vivo (Parte 1)
#     SKIP_TRAIN=1 bash demo_en_vivo.sh   # salta la Parte 1 y va directo a transcribir
# ===========================================================================
# Nota: NO usamos "set -e" a proposito. Queremos controlar nosotros los fallos
# para que la Parte 2 corra pase lo que pase en la Parte 1.
cd "$(dirname "$0")"

# --- Activar el entorno (venv_alumno o venv) ---
if [ -f venv_alumno/bin/activate ]; then
  source venv_alumno/bin/activate
elif [ -f venv/bin/activate ]; then
  source venv/bin/activate
fi

# --- PARTE 0: verificacion previa (preflight). Si falla algo CRITICO, aborta
#     con un mensaje claro ANTES de empezar, no a mitad de la demo. ---
echo
echo "########################################################################"
echo "#  PARTE 0  —  Verificacion previa del entorno (preflight)             #"
echo "########################################################################"
if ! python3 preflight_demo.py; then
  echo
  echo "  [ABORTADO] La verificacion previa encontro un problema critico."
  echo "  Revisa el mensaje de arriba antes de exponer. No se ejecuta la demo."
  exit 1
fi

# --- PARTE 1: mini-entrenamiento en vivo (NO critico; tolerante a fallos) ---
if [ "${SKIP_TRAIN:-0}" = "1" ]; then
  echo
  echo "  (SKIP_TRAIN=1) Se omite el mini-entrenamiento en vivo. Se va a la Parte 2."
else
  echo
  echo "########################################################################"
  echo "#  PARTE 1  —  El modelo ENTRENA localmente (prueba en vivo, 8 pasos)   #"
  echo "#  Salida en ./outputs_demo/  (no toca el modelo final de ./outputs/)   #"
  echo "########################################################################"
  if OUTPUT_DIR=outputs_demo MAX_STEPS=8 MAX_TRAIN_SAMPLES=24 BATCH_SIZE=2 python3 2_train.py; then
    echo "  [OK] El modelo entreno localmente sin problemas."
  else
    echo
    echo "  [AVISO] El mini-entrenamiento en vivo fallo o se interrumpio."
    echo "  No es critico para la demostracion: el modelo FINAL ya esta entrenado"
    echo "  en ./outputs/. Continuamos con la Parte 2 (transcripcion real)."
  fi
fi

# --- PARTE 2: dataset limpio -> modelo entrenado -> transcribe (CRITICO) ---
echo
echo "########################################################################"
echo "#  PARTE 2  —  Dataset limpio  ->  modelo entrenado  ->  TRANSCRIBE     #"
echo "########################################################################"
python3 demo_pipeline.py

echo
echo "========================================================================"
echo "  Demostracion completada — ejecucion 100% local (WSL en esta laptop)."
echo "========================================================================"
