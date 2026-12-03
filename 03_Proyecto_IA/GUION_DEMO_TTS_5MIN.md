# Guion de demostración — Paso 3: Síntesis de voz (MMS-TTS) — 5 minutos

**Dónde encaja:** es la **última pieza** de tu pipeline → **ASR → Traducción → Voz**. Con esto **cierras la cadena completa**: la voz del paciente entra y sale voz entendible para la otra parte.

**Tu respuesta:** así como MMS (habla) y NLLB (traducción) traían quechua nativo, **Meta MMS-TTS** sintetiza voz quechua. Y lo mejor: trae **`quz` (Cusco-Collao), el dialecto EXACTO de tu tesis**. Convierte texto en voz **sin que entrenemos nada**, 100 % local en CPU.

> **Cómo se conecta con el paso 2:** el traductor entrega **texto en quechua**; el sintetizador lo convierte en **voz** para que el paciente la **escuche**. La demo toma textos quechua reales y genera archivos `.wav`.

---

## Antes de empezar (una sola vez, con internet)

MMS-TTS es ligero (~145 MB). Descárgalo antes y verifica:

```bash
cd /mnt/c/Users/User/Desktop/UNSAAC/2026-2/SEMINARIO_2/03_Proyecto_IA
source venv_alumno/bin/activate
python3 -c "from transformers import AutoTokenizer,VitsModel; \
AutoTokenizer.from_pretrained('facebook/mms-tts-quz'); \
VitsModel.from_pretrained('facebook/mms-tts-quz')"
python3 preflight_demo_tts.py     # debe decir: TODO LISTO
```

---

## Minuto a minuto

| Tiempo | Qué dices / muestras |
|---|---|
| **0:00–0:40** · Cierre del pipeline | "Mostré el reconocimiento de voz (paso 1) y la traducción (paso 2). Hoy, la **pieza final**: convertir el texto en quechua de vuelta a **voz**, para que el paciente **escuche** la respuesta. Con esto el sistema queda **completo**." |
| **0:40–1:30** · El puente | "El traductor entrega **texto quechua**. El sintetizador lo convierte en **audio**. Uso textos quechua reales como entrada." |
| **1:30–3:30** · Síntesis en vivo | Corre `bash demo_en_vivo_tts.sh`. "Es **MMS-TTS**, con quechua nativo — y concretamente **`quz`, el dialecto de Cusco**, mi objetivo. Genera un `.wav` por frase en `outputs_tts/`." **Abre un `.wav` y reprodúcelo** para que la clase **oiga** la voz quechua. |
| **3:30–5:00** · Cierre honesto | "Suena natural de fábrica y en el dialecto correcto. Es una **voz genérica**; la tesis (`4_train_tts.py`, GPU) la **afina sobre el MISMO dataset del ASR** (audio + texto en quechua) — sin corpus nuevo. Y así queda cerrada toda la cadena: **voz → texto → traducción → voz**." |

---

## Capturas reales (de la ejecución en tu laptop, CPU)

```
[2/2]  MMS-TTS (facebook/mms-tts-quz) — voz Cusco-Collao (quz)
  Frase 1: Pikunawanmi qayna p'unchay chakraykichispi llamk'arqanchis?
     -> outputs_tts/tts_01.wav   (4.13 s, 16000 Hz, voz quechua)
  Frase 2: Mañakuskayqi asnuta apapuy
     -> outputs_tts/tts_02.wav   (2.27 s, 16000 Hz, voz quechua)
  Frase 3: Allin kawsaypaq kusikuy ancha allinmi.
     -> outputs_tts/tts_03.wav   (2.69 s, 16000 Hz, voz quechua)
```
> **El momento clave de esta demo es AUDITIVO:** reproduce un `.wav` en vivo. Ver texto→archivo está bien, pero **oír** la voz quechua es lo que convence.

---

## Frases clave (por si preguntan)

- **"¿Necesitas otro dataset para entrenar la voz?"** → **No.** El TTS se entrena con pares
  (texto → audio), que es justo `data/metadata.csv`: el **mismo dataset del ASR**. Lo reutilizas tal cual.
- **"¿Por qué el TTS se entrena distinto al ASR y la traducción?"** → El TTS (VITS) se afina de
  forma **adversarial** (generador + discriminador, como una GAN) para que la voz suene natural;
  eso usa la **receta oficial** de finetuning, no el Trainer básico. `4_train_tts.py` lo orquesta.
- **"¿`quz` o `quy`?"** → MMS-TTS trae **ambos**; usamos **`quz` (Cusco)**, que es exactamente
  el dialecto de tu tesis. (En la traducción solo había `quy`; en la voz sí tienes `quz`.)
- **"¿Se envían datos del paciente a la nube?"** → No. Todo corre **local** (clave en salud).

---

## Comandos de la demo (ténlos a la vista)

```bash
bash demo_en_vivo_tts.sh           # preflight + síntesis de voz (.wav en outputs_tts/)
# o por partes:
python3 preflight_demo_tts.py      # checklist (incluye: ¿MMS-TTS descargado?)
python3 demo_pipeline_tts.py       # genera los .wav
N_DEMO=4 python3 demo_pipeline_tts.py
```

> Tras ejecutar, **abre `outputs_tts/` y reproduce los `.wav`**. Todo corre en tu **WSL local** (sin nube).
