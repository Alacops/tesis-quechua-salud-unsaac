# Exploración, limpieza y mapas de calor del corpus de voz quechua (criterios del docente)

Entrega del encargo **«Exploración, limpieza y mapa de calor de un dataset»**
(Msc. Raúl Huillca Huallparimachi), aplicada al corpus **Common Voice 27.0, variedad
quechua sureño `qxp`** (subconjunto `validated`, 22 727 clips) que es la base del
sistema ASR de la tesis.

A diferencia de un dataset tabular, su **tipo primario es audio**. Por eso el análisis
sigue la *matriz maestra* del docente usando **el mapa de calor correcto por tipo de dato**:

| Capa de dato | Mapa / prueba | En esta entrega |
|---|---|---|
| Tabular numérico | Pearson / Spearman + **VIF** | correlaciones de forma del habla |
| Tabular categórico | **Cramér's V** | género, edad, acento, dominio |
| Texto (quechua) | frecuencias / longitud | vocabulario de la transcripción |
| **Audio** | **Mel-espectrograma** | energía frecuencia × tiempo (el mapa central) |

## Estructura (la que exige el docente)

- **4.1 Perfilado y limpieza** — perfilado inicial; limpieza tabular (nulos, duplicados,
  outliers IQR); **limpieza acústica** (SNR, silencios, homologación WAV/16 kHz/mono).
- **4.2 Exploración y relaciones** — univariado; **pruebas de normalidad** (Shapiro-Wilk /
  Kolmogorov-Smirnov + Q-Q) que *justifican* usar Spearman; mapa Pearson/Spearman; **VIF**;
  **Cramér's V**; **Mel-espectrograma** + forma de onda/espectrograma; capa de texto;
  variable objetivo (dominio salud).
- **4.3 Preparación** — selección de variables justificada; normalización de texto
  (preserva la glotalización) + **división train/val/test anti-fuga** (antes de escalar);
  preparación de audio (Mel/MFCC, augmentation solo en train).

## Archivos

```
eda_docente.py               # script reproducible (SEED=42): genera TODO
notebook_analisis.ipynb      # cuaderno comentado en lenguaje simple (datos al inicio), ejecutado
figuras/                     # 13 figuras (fig01…fig13)
informe_docente.tex / .pdf   # informe (11 págs, estructura 4.1/4.2/4.3, cada mapa interpretado)
dataset_limpio_docente.csv   # 21 653 filas aptas para entrenar
muestra_acustica.csv         # QC de audio (SNR, % silencio, RMS) de la muestra
resumen_docente.txt          # bitácora completa de la ejecución
```

## Cómo reproducir

```bash
pip install numpy pandas matplotlib scipy librosa soundfile
python eda_docente.py
# Informe:
pdflatex informe_docente.tex && pdflatex informe_docente.tex
```

> El análisis acústico decodifica una muestra de **2000 clips** (variable `N_AUDIO`); la
> duración se mide sobre el corpus completo. Requiere la carpeta `clips/` del corpus bajo
> `03_Proyecto_IA/` (se autodescubre).

## Hallazgos clave

- **Desbalance severo de género**: 16 079 `female` vs **308** `male` → se declara como
  limitación y obliga a **estratificar el WER por género**.
- **Concentración de hablantes**: 1 de 77 aporta el **8,9 %** del corpus → refuerza la
  partición por hablante como prueba de robustez.
- **Relleno de silencio**: mediana **41,8 %** por clip (SNR mediana **38 dB**, sin clips
  ruidosos) → justifica **recortar silencios** y homologar a WAV 16 kHz mono.
- **No normalidad** (Shapiro/K-S, p ≪ 0,05) → el mapa principal es **Spearman**.
- **Multicolinealidad** solo entre medidas de longitud (esperada; el ASR no las usa como
  features) → sin problema real.
- **`is_healthcare` independiente de la demografía** (Cramér's V ≈ 0): el subconjunto
  clínico (**77,8 %**) no está sesgado por género/edad/acento.
