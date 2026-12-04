# Guion de demostración — Pipeline COMPLETO en cascada — 5 minutos

**Qué demuestras:** el sistema de principio a fin, en una sola corrida. El paciente habla **quechua**, y el médico lo **escucha en español**:

```
AUDIO quechua  →  [1] ASR (MMS)  →  texto quechua
               →  [2] MT  (NLLB) →  texto español
               →  [3] TTS (MMS-TTS) →  AUDIO español
```

Lo potente para el jurado: **se OYE la entrada en quechua y la salida en español**. Todo **100 % local** (sin nube — clave en salud).

---

## Antes de empezar (una sola vez, con internet)

Los 3 modelos deben estar descargados. ASR (MMS) y MT (NLLB) ya los tienes; falta la **voz española** (~145 MB):

```bash
cd /mnt/c/Users/User/Desktop/UNSAAC/2026-2/SEMINARIO_2/03_Proyecto_IA
source venv_alumno/bin/activate
python3 -c "from transformers import AutoTokenizer,VitsModel; \
AutoTokenizer.from_pretrained('facebook/mms-tts-spa'); \
VitsModel.from_pretrained('facebook/mms-tts-spa')"
```

> **Audio en WSL:** la reproducción usa el audio de Windows (`powershell.exe` + `SoundPlayer`). Ya está probado y funciona en tu laptop (Windows 11 + WSLg). Sube el volumen antes de exponer.

---

## El comando (lo único que tecleas en vivo)

```bash
python3 demo_cascada.py --reproducir
```

Esto, para cada audio: imprime la cadena **y reproduce** primero la **entrada en quechua** y luego la **salida en español**. Para 2 ejemplos: `N_DEMO=2 python3 demo_cascada.py --reproducir`.

> El script carga cada modelo, lo usa y lo **libera** antes del siguiente (cuida la RAM de la laptop). La carga tarda ~1–2 min en CPU: **narra mientras carga**.

---

## Minuto a minuto

| Tiempo | Qué dices / muestras |
|---|---|
| **0:00–0:40** · Qué es | "Es mi sistema completo: el paciente habla quechua y el médico lo escucha en español. Tres piezas en cascada: reconocimiento de voz → traducción → síntesis de voz." |
| **0:40–1:40** · Arranca | Ejecuta `python3 demo_cascada.py --reproducir`. Mientras cargan los modelos: "Corre **todo local**, sin internet: los datos del paciente **no salen** de la máquina." |
| **1:40–2:10** · Oír la ENTRADA | Suena el **audio en quechua**. Di: "Esto es lo que diría el paciente." |
| **2:10–3:30** · La cadena | Señala en pantalla: "El **ASR** lo pasó a texto quechua; el **traductor** a español; y el **sintetizador** lo volvió voz." Lee las 3 líneas. |
| **3:30–4:10** · Oír la SALIDA | Suena el **audio en español**. Di: "Y esto es lo que **escucharía el médico**. La cadena se cerró: voz → texto → traducción → voz." |
| **4:10–5:00** · Honestidad | "Los modelos son **nativos sin afinar**: por eso hay errores (dialecto `quy`≠`quz`, léxico clínico) que **se propagan** por la cascada. La tesis afina cada pieza en GPU para reducirlos. Hoy demostré la **cadena completa funcionando de extremo a extremo**." |

---

## Captura real (de tu laptop, CPU) — frase del dominio clínico

```
ENTRADA  audio quechua : common_voice_qxp_42872225.wav (5.1s)   ♪ (se reproduce)
  [1] ASR  (texto quechua) : ipayqa uman na naywanmi unrocan
  [2] MT   (texto español) : mi cabeza no está enferma
  [3] TTS  (audio español) : outputs_tts/cascada_01_salida_es.wav (3.0s)   ♪ (se reproduce)
  (referencia humana       : Ipayqa uma nanaywanmi unqushan = 'su tía está enferma con dolor de cabeza')
```

> **Nota honesta para el jurado:** es la **línea base nativa sin afinar** (falta la GPU robusta para el *fine-tuning*). Por eso el WER es alto (~78 % en estas frases clínicas) y aquí el sentido se invierte: justo la brecha que la tesis corrige afinando cada pieza sobre el corpus clínico `quz`.

---

## Plan B (a prueba de fallos)

Si la reproducción automática fallara en el momento, **pre-genera** los audios antes de clase:

```bash
N_DEMO=2 python3 demo_cascada.py        # sin --reproducir: solo genera los .wav
```

y en clase abre la carpeta `outputs_tts/` en Windows y haz **doble clic** en:
- la entrada: `data/audios/common_voice_qxp_*.wav` (quechua)
- la salida:  `outputs_tts/cascada_01_salida_es.wav` (español)

Así el audio está garantizado aunque la reproducción en vivo falle.

---

## Frases clave (por si preguntan)

- **"¿Es un solo modelo?"** → No: son **tres modelos en cascada**, cada uno entrenable por separado.
  Se conectan pasándose texto.
- **"¿Por qué se oye raro / hay errores?"** → Son modelos **nativos sin afinar** y los errores del ASR
  **se propagan** al traductor. Es justo lo que la tesis corrige afinando cada pieza (ASR→quz,
  MT→clínico, TTS→hablante). Hoy demuestro la **arquitectura completa**, no el sistema final.
- **"¿Y el sentido inverso (médico→paciente)?"** → Igual, cambiando idiomas: español→quechua, y la
  voz de salida sería `mms-tts-quz`. La demo `demo_pipeline_mt.py` ya muestra ese sentido en texto.

---

## Resumen de comandos

```bash
python3 demo_cascada.py --reproducir          # Plan A: cascada + oír entrada y salida
N_DEMO=2 python3 demo_cascada.py --reproducir # 2 ejemplos
N_DEMO=2 python3 demo_cascada.py              # Plan B: solo generar .wav (reproducir a mano)
AUDIO_IDX=5 python3 demo_cascada.py --reproducir   # empezar en otro audio del dataset
```
