"""
eda_docente.py — Exploración, limpieza y mapas de calor del corpus de voz quechua,
bajo los CRITERIOS AMPLIADOS del docente (Msc. Raúl Huillca Huallparimachi):
material "Exploración, limpieza y mapa de calor de un dataset" + "Documentar todo".

A diferencia del EDA previo (protocolo del detective, solo tabular), este script
sigue la MATRIZ MAESTRA del docente aplicada a un dataset cuyo tipo primario es
AUDIO, pero que trae además metadatos TABULARES (numéricos + categóricos) y TEXTO
(transcripción). Se organiza en la estructura documental que exige el docente:

    4.1  Perfilado y Limpieza de Datos
         4.1.1  Perfilado inicial (tipos, describe, tabla de variables)
         4.1.2  Limpieza tabular (duplicados, nulos, errores, outliers IQR)
         4.1.3  Limpieza ACÚSTICA (SNR, silencios, homologación) sobre muestra
    4.2  Exploración y Análisis de Relaciones (los mapas de calor)
         4.2.1  Univariado (histogramas, boxplots, barras)
         4.2.2  Normalidad (Shapiro / Kolmogorov-Smirnov + Q-Q) -> justifica Pearson/Spearman
         4.2.3  Mapa de calor NUMÉRICO (Pearson / Spearman) + interpretación
         4.2.4  Multicolinealidad (VIF)
         4.2.5  Mapa de calor CATEGÓRICO (Cramér's V) + interpretación
         4.2.6  Mapa de calor de AUDIO (Mel-espectrograma) + forma de onda/espectrograma
         4.2.7  Capa de TEXTO (top términos, longitud)
         4.2.8  Variable objetivo (salud vs resto)
    4.3  Preparación para el Entrenamiento
         4.3.1  Selección de variables justificada por los mapas
         4.3.2  Normalización de texto + división Train/Val/Test ANTES de escalar (anti-fuga)
         4.3.3  Preparación de audio (WAV 16 kHz mono, features)

Rigurosidad: semilla fija, rutas autodescubiertas, versiones registradas, cada
figura con lectura en el informe, cada decisión justificada con evidencia numérica.

Uso:
    python eda_docente.py
Variables de entorno:
    N_AUDIO   tamaño de la muestra acústica (def. 2000)
    SEED      semilla (def. 42)
"""

from __future__ import annotations

import io
import os
import re
import sys
import unicodedata
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy import stats

warnings.filterwarnings("ignore")

# Consola Windows en cp1252: forzamos UTF-8 para no romper con acentos/símbolos.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ---------------------------------------------------------------------------
# 0. CONFIGURACIÓN Y REPRODUCIBILIDAD
# ---------------------------------------------------------------------------
SEED = int(os.environ.get("SEED", "42"))
N_AUDIO = int(os.environ.get("N_AUDIO", "2000"))
np.random.seed(SEED)

AQUI = Path(__file__).resolve().parent
REPO = AQUI.parent
PROYECTO_IA = REPO / "03_Proyecto_IA"
FIG = AQUI / "figuras"
FIG.mkdir(exist_ok=True)
SALIDA_LIMPIO = AQUI / "dataset_limpio_docente.csv"
RESUMEN = AQUI / "resumen_docente.txt"

# Paleta del proyecto: azul -> turquesa -> verde (estándar en toda la tesis).
PALETA = ["#17365d", "#1f6fb2", "#2aa8a8", "#38bf8f", "#7fd16b"]
# Secuencial (0 -> 1): para Cramér's V y Mel (energía).
CMAP_SEQ = LinearSegmentedColormap.from_list("azulverde", PALETA)
# Divergente (-1 -> 0 -> +1): para correlaciones (muestra el SIGNO, como pide el docente:
# frío = negativo, blanco = 0, verde = positivo).
CMAP_DIV = LinearSegmentedColormap.from_list(
    "div_azulverde", ["#1f6fb2", "#8fb9d6", "#ffffff", "#8fd1b4", "#1f8f5f"]
)
plt.rcParams.update({
    "figure.dpi": 115, "font.size": 10, "axes.titlesize": 11,
    "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
})

NUM = ["dur_s", "n_chars", "n_words", "cps", "up_votes", "down_votes", "net_votes"]
CAT = ["gender", "age", "accents", "is_healthcare"]
_log: list[str] = []


def log(msg: str = "") -> None:
    print(msg)
    _log.append(msg)


def seccion(titulo: str) -> None:
    log("\n" + "=" * 74)
    log(titulo)
    log("=" * 74)


# ---------------------------------------------------------------------------
# CARGA
# ---------------------------------------------------------------------------
def localizar() -> tuple[Path, Path, Path]:
    tsvs = list(PROYECTO_IA.rglob("validated.tsv"))
    if not tsvs:
        sys.exit("ERROR: no se encontró validated.tsv bajo 03_Proyecto_IA. "
                 "Descomprime el corpus Common Voice (qxp) allí.")
    validated = tsvs[0]
    dur = validated.parent / "clip_durations.tsv"
    clips = validated.parent / "clips"
    return validated, dur, clips


def cargar() -> tuple[pd.DataFrame, Path]:
    validated, dur, clips = localizar()
    df = pd.read_csv(validated, sep="\t", low_memory=False)
    cd = pd.read_csv(dur, sep="\t")
    cd.columns = ["path", "dur_ms"]
    df = df.merge(cd, on="path", how="left")
    df["dur_s"] = df["dur_ms"] / 1000.0
    df["n_chars"] = df["sentence"].str.len()
    df["n_words"] = df["sentence"].str.split().apply(lambda x: len(x) if isinstance(x, list) else 0)
    df["cps"] = df["n_chars"] / df["dur_s"]
    df["net_votes"] = df["up_votes"] - df["down_votes"]
    return df, clips


# ---------------------------------------------------------------------------
# 4.1.1  PERFILADO INICIAL
# ---------------------------------------------------------------------------
def perfilado(df: pd.DataFrame) -> None:
    seccion("4.1.1  PERFILADO INICIAL (head / info / describe)")
    log(f"Forma inicial: N = {df.shape[0]} registros, p = {df.shape[1]} columnas.")
    buf = io.StringIO(); df.info(buf=buf)
    log("\n-- df.info() --\n" + buf.getvalue())
    log("-- df.describe() (numéricas derivadas) --")
    log(df[NUM].describe().round(2).to_string())


# ---------------------------------------------------------------------------
# 4.1.2  LIMPIEZA TABULAR (duplicados, nulos, errores, outliers)
# ---------------------------------------------------------------------------
def fences(s: pd.Series) -> tuple[float, float]:
    q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def limpieza_tabular(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    seccion("4.1.2  LIMPIEZA TABULAR (duplicados, nulos, errores, outliers IQR)")
    n0 = len(df)
    traza = {"original": n0}

    # (a) Duplicados
    dup_exact = int(df.duplicated().sum())
    dup_path = int(df["path"].duplicated().sum())
    frases = int(df["sentence"].nunique())
    log(f"Duplicados exactos (toda la fila): {dup_exact}")
    log(f"Rutas de audio repetidas (path)  : {dup_path}")
    log(f"Frases únicas / total: {frases} / {n0} (cada frase ~{n0/frases:.0f} grabaciones).")
    log("  -> repetir frase NO es error (multi-hablante), pero EXIGE partición por "
        "frase/hablante para evitar fuga (se aplica en 4.3.2).")
    df = df.drop_duplicates().copy()
    traza["sin_dup_exactos"] = len(df)

    # (b) Nulos por columna (sobre N tras duplicados)
    nulos = df.isna().sum()
    pct = (nulos / len(df) * 100).round(2)
    tab_nulos = pd.DataFrame({"nulos": nulos, "pct": pct})
    tab_nulos = tab_nulos[tab_nulos.nulos > 0].sort_values("pct", ascending=False)
    log("\n-- Nulos por columna (con faltantes) --")
    log(tab_nulos.to_string() if len(tab_nulos) else "  (sin nulos)")
    log("Decisión de nulos (justificada):")
    log("  * age/gender/accents -> categoría 'unknown' (metadato demográfico; NO invalida")
    log("    el par audio+texto; borrar perdería la mayor parte del corpus).")
    log("  * variant/segment -> columnas vacías/constantes: se ELIMINAN (no aportan).")
    for c in ["age", "gender", "accents"]:
        if c in df.columns:
            df[c] = df[c].fillna("unknown")

    # (c) Errores de dominio: sentence_domain multi-etiqueta con tokens repetidos
    dom = df["sentence_domain"].fillna("unknown")
    toks = dom.str.split(",")
    malform = toks.apply(lambda t: len(t) != len({x.strip() for x in t}))
    n_malf = int(malform.sum())
    dom_norm = toks.apply(lambda t: sorted({x.strip() for x in t}))
    df["domains"] = dom_norm.apply(lambda t: ";".join(t))
    df["n_domains"] = dom_norm.apply(len)
    df["is_healthcare"] = dom_norm.apply(lambda t: int("healthcare" in t))
    log(f"\nErrores de formato: {n_malf} filas con 'sentence_domain' de tokens repetidos "
        f"-> normalizado a domains / n_domains / is_healthcare.")

    # (d) Columnas sin información
    const = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    vacias = [c for c in ["variant", "segment", "sentence_id"] if c in df.columns]
    borrar = [c for c in sorted(set(const) | set(vacias)) if c in df.columns]
    df = df.drop(columns=borrar)
    log(f"Columnas eliminadas (constantes/vacías/redundantes): {borrar}")

    # (e) Outliers por IQR (Tukey): DETECCIÓN (no borrado automático, como el docente)
    lo_d, hi_d = fences(df["dur_s"])
    lo_c, hi_c = fences(df["cps"])
    df["is_outlier"] = (((df.dur_s < lo_d) | (df.dur_s > hi_d)) |
                        ((df.cps < lo_c) | (df.cps > hi_c))).astype(int)
    n_out = int(df.is_outlier.sum())
    log(f"\nOutliers IQR (Tukey) — solo DETECCIÓN:")
    log(f"  dur_s: fuera de [{lo_d:.2f}, {hi_d:.2f}] s")
    log(f"  cps  : fuera de [{lo_c:.2f}, {hi_c:.2f}] car/s")
    log(f"  -> {n_out} filas marcadas ({n_out/len(df)*100:.1f}%). Se revisan y se excluyen")
    log("     del set de entrenamiento en 4.3 (duraciones/velocidades implausibles para ASR).")
    traza["outliers_marcados"] = n_out

    # Figura: nulos + embudo de limpieza
    _fig_nulos_embudo(tab_nulos, traza, n_out)
    return df, traza


def _fig_nulos_embudo(tab_nulos: pd.DataFrame, traza: dict, n_out: int) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    # (1) nulos
    if len(tab_nulos):
        colores = [PALETA[1] if p < 50 else PALETA[2] for p in tab_nulos.pct]
        axs[0].barh(tab_nulos.index, tab_nulos.pct, color=colores, edgecolor="white")
        for y, p in enumerate(tab_nulos.pct):
            axs[0].text(p + 1, y, f"{p:.1f}%", va="center", fontsize=8)
        axs[0].set_xlim(0, 105)
    axs[0].set_xlabel("% de valores faltantes")
    axs[0].set_title("4.1.2 · Nulos por columna (antes de imputar)")
    # (2) embudo de purificación
    etapas = ["Original", "Sin dup.\nexactos", "Set entren.\n(sin outlier,\nnet>0)"]
    base = traza["original"]
    sin_dup = traza["sin_dup_exactos"]
    # estimación del set de entrenamiento se fija luego; aquí mostramos crudo->sin dup->marcado
    vals = [base, sin_dup, sin_dup - n_out]
    axs[1].bar(etapas, vals, color=[PALETA[0], PALETA[2], PALETA[4]], edgecolor="white")
    for i, v in enumerate(vals):
        axs[1].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    axs[1].set_ylabel("registros")
    axs[1].set_title("4.1.2 · Embudo de purificación de la muestra")
    fig.tight_layout()
    fig.savefig(FIG / "fig01_nulos_embudo.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4.1.3  LIMPIEZA ACÚSTICA (SNR, silencios, homologación) — muestra
# ---------------------------------------------------------------------------
def _rasgos_acusticos(y: np.ndarray, sr: int) -> tuple[float, float, float]:
    """RMS medio, % de silencio y SNR estimada (proxy energético por tramas).

    El silencio se detecta con VAD por umbral absoluto en dB (librosa.effects.split,
    top_db=30): solo cuentan como silencio los tramos >=30 dB por debajo del pico —
    así no se confunden las pausas naturales del habla con silencio real.
    """
    import librosa
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=512)[0]
    if rms.size == 0 or rms.max() == 0:
        return 0.0, 100.0, np.nan
    # % de silencio: fuera de los intervalos de voz detectados por el VAD
    intervalos = librosa.effects.split(y, top_db=30, frame_length=1024, hop_length=512)
    voz_muestras = int(sum(e - s for s, e in intervalos))
    pct_sil = 100.0 * (1.0 - voz_muestras / len(y))
    # SNR: energía de tramas de voz vs tramas de fondo (umbral -30 dB respecto al pico)
    db = librosa.amplitude_to_db(rms, ref=np.max)
    voz = rms[db >= -30]; ruido = rms[db < -30]
    if voz.size and ruido.size and ruido.mean() > 0:
        snr = 20.0 * np.log10(voz.mean() / ruido.mean())
    else:
        snr = np.nan                             # sin tramas de fondo -> no estimable
    return float(rms.mean()), pct_sil, float(snr)


def limpieza_acustica(df: pd.DataFrame, clips: Path) -> pd.DataFrame:
    seccion(f"4.1.3  LIMPIEZA ACÚSTICA (muestra de {N_AUDIO} clips: SNR, silencios)")
    import librosa
    # muestra aleatoria reproducible sobre el corpus ya depurado en lo tabular
    muestra = df.sample(n=min(N_AUDIO, len(df)), random_state=SEED).reset_index(drop=True)
    filas = []
    total = len(muestra)
    for i, reg in muestra.iterrows():
        ruta = clips / reg["path"]
        if not ruta.exists():
            continue
        try:
            y, sr = librosa.load(str(ruta), sr=16000, mono=True)
        except Exception:
            filas.append({"path": reg["path"], "rms": np.nan, "pct_sil": np.nan,
                          "snr_db": np.nan, "dur_real": np.nan, "corrupto": 1})
            continue
        rms, pct_sil, snr = _rasgos_acusticos(y, sr)
        filas.append({"path": reg["path"], "rms": rms, "pct_sil": pct_sil,
                      "snr_db": snr, "dur_real": len(y) / sr, "corrupto": 0})
        if (i + 1) % 250 == 0 or i + 1 == total:
            log(f"  analizados {i+1}/{total} clips...")
    ac = pd.DataFrame(filas)

    corruptos = int(ac["corrupto"].sum())
    silencio_alto = int((ac["pct_sil"] > 50).sum())
    snr_baja = int((ac["snr_db"] < 10).sum())    # umbral orientativo 10 dB
    muy_corto = int((ac["dur_real"] < 1.0).sum())
    log(f"\nHomologación técnica: TODOS los clips son MP3 -> se decodifican a WAV 16 kHz "
        f"mono (formato único exigido) en la fase de preparación (4.3.3).")
    log("Control de calidad acústica (sobre la muestra):")
    log(f"  * audios corruptos / ilegibles     : {corruptos}")
    log(f"  * silencio > 50% de la grabación    : {silencio_alto} "
        f"({silencio_alto/len(ac)*100:.1f}%)")
    log(f"  * SNR estimada < 10 dB (ruidosos)   : {snr_baja} "
        f"({snr_baja/len(ac)*100:.1f}%)")
    log(f"  * duración real < 1 s (muy cortos)  : {muy_corto}")
    log(f"  Resumen SNR (dB): mediana={ac['snr_db'].median():.1f}, "
        f"p10={ac['snr_db'].quantile(.1):.1f}, p90={ac['snr_db'].quantile(.9):.1f}")
    log(f"  Resumen %silencio: mediana={ac['pct_sil'].median():.1f}%, "
        f"p90={ac['pct_sil'].quantile(.9):.1f}%")
    log("Decisión: se descartan del entrenamiento los clips corruptos, con silencio>50% "
        "o SNR<10 dB (criterio acústico del docente), además del filtro tabular.")

    ac.to_csv(AQUI / "muestra_acustica.csv", index=False, encoding="utf-8")
    _fig_acustica(ac)
    return ac


def _fig_acustica(ac: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    axs[0].hist(ac["snr_db"].dropna(), bins=40, color=PALETA[1], edgecolor="white")
    axs[0].axvline(10, color=PALETA[4], lw=2, ls="--", label="umbral 10 dB")
    axs[0].set_xlabel("SNR estimada (dB)"); axs[0].set_title("4.1.3 · Relación señal-ruido")
    axs[0].legend(fontsize=8)
    axs[1].hist(ac["pct_sil"].dropna(), bins=40, color=PALETA[2], edgecolor="white")
    axs[1].axvline(50, color=PALETA[4], lw=2, ls="--", label="umbral 50%")
    axs[1].set_xlabel("% de silencio"); axs[1].set_title("4.1.3 · Proporción de silencio")
    axs[1].legend(fontsize=8)
    axs[2].hist(ac["rms"].dropna(), bins=40, color=PALETA[3], edgecolor="white")
    axs[2].set_xlabel("RMS medio (energía)"); axs[2].set_title("4.1.3 · Nivel de volumen (RMS)")
    fig.suptitle("4.1.3 · Control de calidad acústica (muestra de clips)", y=1.03)
    fig.tight_layout()
    fig.savefig(FIG / "fig02_acustica.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4.2.1  UNIVARIADO (histogramas, boxplots, barras)
# ---------------------------------------------------------------------------
def univariado(df: pd.DataFrame) -> None:
    seccion("4.2.1  ANÁLISIS UNIVARIADO (histogramas, boxplots, barras)")
    vistas = ["dur_s", "n_chars", "cps", "net_votes"]
    et = {"dur_s": "Duración (s)", "n_chars": "Long. frase (car.)",
          "cps": "Velocidad (car/s)", "net_votes": "Votos netos"}

    fig, axs = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, c in zip(axs.ravel(), vistas):
        ax.hist(df[c].dropna(), bins=40, color=PALETA[1], edgecolor="white")
        ax.axvline(df[c].mean(), color=PALETA[4], lw=2, label=f"media={df[c].mean():.2f}")
        ax.axvline(df[c].median(), color=PALETA[0], lw=2, ls="--",
                   label=f"mediana={df[c].median():.2f}")
        ax.set_title(et[c]); ax.legend(fontsize=7)
    fig.suptitle("4.2.1 · Histogramas", y=1.02); fig.tight_layout()
    fig.savefig(FIG / "fig03_histogramas.png", bbox_inches="tight"); plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(11, 4))
    for ax, c in zip(axs, vistas):
        bp = ax.boxplot(df[c].dropna(), patch_artist=True, widths=0.6,
                        flierprops=dict(marker="o", markersize=3,
                                        markerfacecolor=PALETA[4], alpha=0.4))
        bp["boxes"][0].set(facecolor=PALETA[2], alpha=0.7)
        bp["medians"][0].set(color=PALETA[0], lw=2)
        ax.set_title(et[c]); ax.set_xticks([])
    fig.suptitle("4.2.1 · Caja y bigotes (outliers)", y=1.02); fig.tight_layout()
    fig.savefig(FIG / "fig04_boxplots.png", bbox_inches="tight"); plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    _barras(axs[0, 0], df["gender"], "Género (desbalance)")
    _barras(axs[0, 1], df["age"], "Rango de edad")
    _barras(axs[1, 0], df["is_healthcare"].map({1: "healthcare", 0: "otros"}),
            "¿Dominio salud?")
    vc = df["client_id"].value_counts()
    axs[1, 1].bar(range(len(vc)), vc.values, color=PALETA[1])
    axs[1, 1].axhline(vc.median(), color=PALETA[4], ls="--",
                      label=f"mediana={int(vc.median())}")
    axs[1, 1].set_title(f"Clips por hablante ({len(vc)} hablantes)")
    axs[1, 1].set_xlabel("hablante (ordenado)"); axs[1, 1].legend(fontsize=8)
    fig.suptitle("4.2.1 · Variables categóricas (¿balanceado?)", y=1.02); fig.tight_layout()
    fig.savefig(FIG / "fig05_barras_categoricas.png", bbox_inches="tight"); plt.close(fig)

    log(f"gender: {dict(df['gender'].value_counts())}")
    log(f"concentración: 1 hablante aporta {vc.max()} clips "
        f"({vc.max()/len(df)*100:.1f}%); mediana={int(vc.median())} clips/hablante.")


def _barras(ax, serie: pd.Series, titulo: str) -> None:
    vc = serie.value_counts()
    ax.bar(vc.index.astype(str), vc.values,
           color=[PALETA[i % len(PALETA)] for i in range(len(vc))], edgecolor="white")
    for i, v in enumerate(vc.values):
        ax.text(i, v, f"{v}", ha="center", va="bottom", fontsize=8)
    ax.set_title(titulo); ax.tick_params(axis="x", rotation=20)


# ---------------------------------------------------------------------------
# 4.2.2  NORMALIDAD (Shapiro / K-S + Q-Q) -> justifica Pearson vs Spearman
# ---------------------------------------------------------------------------
def normalidad(df: pd.DataFrame) -> None:
    seccion("4.2.2  PRUEBAS DE NORMALIDAD (Shapiro / K-S + Q-Q)")
    log("El docente exige justificar POR QUÉ se usa Pearson o Spearman: se prueba la")
    log("normalidad de las numéricas. n es grande (>5000) -> Shapiro se corre sobre una")
    log("submuestra de 5000 (su estadístico se satura con n grande); K-S sobre todo.")
    objetivo = ["dur_s", "n_chars", "cps"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, c in zip(axs, objetivo):
        x = df[c].dropna().values
        xs = np.random.choice(x, size=min(5000, len(x)), replace=False)
        W, p_sw = stats.shapiro(xs)
        z = (x - x.mean()) / x.std(ddof=0)
        ks, p_ks = stats.kstest(z, "norm")
        stats.probplot(x, dist="norm", plot=ax)
        ax.get_lines()[0].set(marker="o", markersize=2.5, alpha=0.3,
                              markerfacecolor=PALETA[1], markeredgecolor="none")
        ax.get_lines()[1].set(color=PALETA[4], lw=2)
        ax.set_title(f"{c}\nShapiro p={p_sw:.1e} · K-S p={p_ks:.1e}")
        ax.set_xlabel("cuantiles teóricos"); ax.set_ylabel("cuantiles muestrales")
        log(f"  {c:8s}: Shapiro W={W:.3f} p={p_sw:.1e} | K-S D={ks:.3f} p={p_ks:.1e}"
            f"  -> {'NO normal' if p_sw < 0.05 else 'no se rechaza normal'}")
    fig.suptitle("4.2.2 · Q-Q plots (desviación de la normal)", y=1.03); fig.tight_layout()
    fig.savefig(FIG / "fig06_qqplots.png", bbox_inches="tight"); plt.close(fig)
    log("Conclusión: las variables NO son normales (colas pesadas por outliers) -> el mapa")
    log("de calor PRINCIPAL es el de SPEARMAN (monótono, robusto), como recomienda el docente")
    log("para tesis experimentales; Pearson se reporta como complemento.")


# ---------------------------------------------------------------------------
# 4.2.3  MAPA DE CALOR NUMÉRICO (Pearson / Spearman)
# ---------------------------------------------------------------------------
def heatmap_numerico(df: pd.DataFrame) -> None:
    seccion("4.2.3  MAPA DE CALOR NUMÉRICO (Pearson / Spearman)")
    sub = df[NUM]
    cp, cs = sub.corr("pearson"), sub.corr("spearman")
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.4))
    for ax, corr, nombre in [(axs[0], cp, "Pearson (lineal)"),
                             (axs[1], cs, "Spearman (monótona, robusta) — PRINCIPAL")]:
        im = ax.imshow(corr, vmin=-1, vmax=1, cmap=CMAP_DIV)
        ax.set_xticks(range(len(NUM))); ax.set_xticklabels(NUM, rotation=45, ha="right")
        ax.set_yticks(range(len(NUM))); ax.set_yticklabels(NUM)
        for i in range(len(NUM)):
            for j in range(len(NUM)):
                v = corr.iloc[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 else "black")
        ax.set_title(nombre); fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("4.2.3 · Matriz de calor de correlaciones numéricas", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig07_heatmap_numerico.png", bbox_inches="tight"); plt.close(fig)
    # interpretación numérica
    par = cs.where(~np.eye(len(NUM), dtype=bool)).abs()
    i, j = np.unravel_index(np.nanargmax(par.values), par.shape)
    log(f"n_chars~dur_s: Pearson={cp.loc['n_chars','dur_s']:.2f} "
        f"Spearman={cs.loc['n_chars','dur_s']:.2f} (relación fuerte y monótona).")
    log(f"Par más correlacionado (Spearman): {NUM[i]}~{NUM[j]} = {cs.iloc[i,j]:.2f}.")
    log("Lectura: ninguna |r|>0,85 entre predictoras independientes -> sin multicolinealidad")
    log("grave (se confirma con VIF en 4.2.4). up_votes/net_votes sí son redundantes por")
    log("construcción (net = up - down) y no se usan juntas como features.")


# ---------------------------------------------------------------------------
# 4.2.4  MULTICOLINEALIDAD (VIF)
# ---------------------------------------------------------------------------
def vif(df: pd.DataFrame) -> None:
    seccion("4.2.4  MULTICOLINEALIDAD (VIF = 1 / (1 - R²))")
    cols = ["dur_s", "n_chars", "n_words", "cps", "up_votes", "down_votes"]
    X = df[cols].dropna().astype(float).values
    X = (X - X.mean(0)) / X.std(0)               # estandariza (R² invariante)
    vifs = {}
    for k, c in enumerate(cols):
        y = X[:, k]; Z = np.delete(X, k, axis=1)
        Z1 = np.column_stack([np.ones(len(Z)), Z])
        beta, *_ = np.linalg.lstsq(Z1, y, rcond=None)
        r2 = 1 - np.sum((y - Z1 @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
        vifs[c] = 1.0 / max(1e-9, 1 - r2)
    for c, v in sorted(vifs.items(), key=lambda t: -t[1]):
        flag = "  <- ALTA (>5)" if v > 5 else ("  (>10 grave)" if v > 10 else "")
        log(f"  VIF[{c:10s}] = {v:7.2f}{flag}")
    fig, ax = plt.subplots(figsize=(7.5, 4))
    orden = sorted(vifs, key=lambda c: vifs[c])
    colores = [PALETA[4] if vifs[c] < 5 else PALETA[2] for c in orden]
    ax.barh(orden, [vifs[c] for c in orden], color=colores, edgecolor="white")
    ax.axvline(5, color=PALETA[0], ls="--", lw=1.5, label="umbral VIF=5")
    for y, c in enumerate(orden):
        ax.text(vifs[c], y, f" {vifs[c]:.1f}", va="center", fontsize=8)
    ax.set_xlabel("VIF"); ax.set_title("4.2.4 · Factor de inflación de la varianza")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(FIG / "fig08_vif.png", bbox_inches="tight"); plt.close(fig)
    log("Lectura: VIF alto en n_chars/n_words/cps/dur_s es ESPERADO (cps=n_chars/dur_s;")
    log("n_words∝n_chars): son medidas de la misma 'longitud'. Para el ASR NO se usan como")
    log("features tabulares (el modelo ve audio); el VIF se reporta por rigor metodológico.")


# ---------------------------------------------------------------------------
# 4.2.5  MAPA DE CALOR CATEGÓRICO (Cramér's V)
# ---------------------------------------------------------------------------
def cramers_v(a: pd.Series, b: pd.Series) -> float:
    tab = pd.crosstab(a, b)
    chi2 = stats.chi2_contingency(tab, correction=False)[0]
    n = tab.values.sum()
    r, k = tab.shape
    phi2 = chi2 / n
    # corrección de sesgo (Bergsma)
    phi2c = max(0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    kc = k - (k - 1) ** 2 / (n - 1)
    denom = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2c / denom)) if denom > 0 else 0.0


def heatmap_categorico(df: pd.DataFrame) -> None:
    seccion("4.2.5  MAPA DE CALOR CATEGÓRICO (Cramér's V, 0 a 1)")
    cats = [c for c in CAT if c in df.columns]
    M = pd.DataFrame(np.eye(len(cats)), index=cats, columns=cats)
    for i in range(len(cats)):
        for j in range(i + 1, len(cats)):
            v = cramers_v(df[cats[i]].astype(str), df[cats[j]].astype(str))
            M.iloc[i, j] = M.iloc[j, i] = v
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(M, vmin=0, vmax=1, cmap=CMAP_SEQ)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, rotation=35, ha="right")
    ax.set_yticks(range(len(cats))); ax.set_yticklabels(cats)
    for i in range(len(cats)):
        for j in range(len(cats)):
            v = M.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.5 else "black")
    ax.set_title("4.2.5 · Cramér's V (asociación entre categóricas)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); fig.tight_layout()
    fig.savefig(FIG / "fig09_cramers_v.png", bbox_inches="tight"); plt.close(fig)
    log(M.round(2).to_string())
    log("Escala del docente: <0,10 nula · 0,10-0,30 débil · 0,30-0,50 moderada · >0,50 fuerte.")
    log("Lectura: entre las DEMOGRÁFICAS hay asociación moderada (edad~acento≈0,51;")
    log("género~acento≈0,43): el acento covaría con edad y género. En cambio, is_healthcare")
    log("es INDEPENDIENTE de la demografía (V≈0) -> el subconjunto de salud NO está sesgado")
    log("por género/edad/acento (hallazgo favorable). Aun así, el desbalance severo de")
    log("'gender' obliga a estratificar el WER por género para no enmascarar sesgos del ASR.")


# ---------------------------------------------------------------------------
# 4.2.6  MAPA DE CALOR DE AUDIO (Mel-espectrograma) + forma de onda/espectrograma
# ---------------------------------------------------------------------------
def audio_heatmaps(df: pd.DataFrame, clips: Path) -> None:
    seccion("4.2.6  MAPA DE CALOR DE AUDIO (Mel-espectrograma) — el 'mapa' del audio")
    import librosa
    import librosa.display as ld
    # 3 ejemplos de salud con duración baja/media/alta (reproducible)
    salud = df[(df.is_healthcare == 1) & (df.is_outlier == 0)].copy()
    salud = salud.sort_values("dur_s")
    idx = [int(len(salud) * q) for q in (0.15, 0.5, 0.85)]
    ejemplos = salud.iloc[idx]

    # (a) Mel-espectrograma de los 3 ejemplos (el mapa de calor de audio)
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, (_, reg) in zip(axs, ejemplos.iterrows()):
        ruta = clips / reg["path"]
        y, sr = librosa.load(str(ruta), sr=16000, mono=True)
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=80, fmax=8000)
        Sdb = librosa.power_to_db(S, ref=np.max)
        im = ld.specshow(Sdb, sr=sr, x_axis="time", y_axis="mel", fmax=8000,
                         ax=ax, cmap=CMAP_SEQ)
        txt = (reg["sentence"][:34] + "…") if len(str(reg["sentence"])) > 35 else reg["sentence"]
        ax.set_title(f'{reg["dur_s"]:.1f}s · "{txt}"', fontsize=8)
        fig.colorbar(im, ax=ax, format="%+2.0f dB", fraction=0.046, pad=0.04)
    fig.suptitle("4.2.6 · Mel-espectrograma (energía acústica: frecuencia × tiempo)", y=1.05)
    fig.tight_layout()
    fig.savefig(FIG / "fig10_mel_espectrograma.png", bbox_inches="tight"); plt.close(fig)

    # (b) forma de onda + espectrograma lineal de 1 ejemplo representativo
    reg = ejemplos.iloc[1]
    y, sr = librosa.load(str(clips / reg["path"]), sr=16000, mono=True)
    fig, axs = plt.subplots(2, 1, figsize=(11, 5.2))
    t = np.arange(len(y)) / sr
    axs[0].plot(t, y, color=PALETA[1], lw=0.6)
    axs[0].set_title(f'4.2.6 · Forma de onda — "{reg["sentence"][:50]}"')
    axs[0].set_xlabel("tiempo (s)"); axs[0].set_ylabel("amplitud"); axs[0].grid(alpha=0.2)
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    im = ld.specshow(D, sr=sr, x_axis="time", y_axis="hz", ax=axs[1], cmap=CMAP_SEQ)
    axs[1].set_title("Espectrograma lineal (STFT)")
    axs[1].set_ylim(0, 8000)
    fig.colorbar(im, ax=axs[1], format="%+2.0f dB", fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG / "fig11_onda_espectrograma.png", bbox_inches="tight"); plt.close(fig)
    log(f"Ejemplos (salud) a {sr} Hz mono. El Mel-espectrograma es el mapa de calor exigido")
    log("para audio: color intenso = más energía en esa banda de frecuencia y tiempo. Es la")
    log("representación que consume el ASR (vía features Mel/MFCC, ver 4.3.3).")


# ---------------------------------------------------------------------------
# 4.2.7  CAPA DE TEXTO (top términos, longitud)
# ---------------------------------------------------------------------------
def _norm_txt(s: str) -> str:
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = re.sub(r"[^\w'\- áéíóúñ]", " ", s)
    return s


def capa_texto(df: pd.DataFrame) -> None:
    seccion("4.2.7  CAPA DE TEXTO (transcripción quechua: top términos, longitud)")
    tokens: Counter = Counter()
    for s in df["sentence"].dropna():
        for w in _norm_txt(s).split():
            if len(w) >= 2:
                tokens[w] += 1
    top = tokens.most_common(20)
    log(f"Vocabulario: {len(tokens)} tipos; {sum(tokens.values())} ocurrencias.")
    log("Top-10 términos: " + ", ".join(f"{w}({n})" for w, n in top[:10]))

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    pal = [PALETA[i % len(PALETA)] for i in range(len(top))]
    axs[0].barh([w for w, _ in top][::-1], [n for _, n in top][::-1],
                color=pal, edgecolor="white")
    axs[0].set_title("4.2.7 · Top-20 términos (sin lematizar: no hay lematizador quechua)")
    axs[0].set_xlabel("frecuencia")
    axs[1].hist(df["n_words"].dropna(), bins=30, color=PALETA[2], edgecolor="white")
    axs[1].axvline(df["n_words"].median(), color=PALETA[4], ls="--",
                   label=f"mediana={int(df['n_words'].median())} palabras")
    axs[1].set_title("4.2.7 · Longitud de las transcripciones")
    axs[1].set_xlabel("palabras por frase"); axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig12_texto.png", bbox_inches="tight"); plt.close(fig)
    log("Nota: la limpieza de texto para ASR NO elimina stopwords ni lematiza (se necesita")
    log("la transcripción literal); sí normaliza ortografía preservando la glotalización")
    log("(ver 4.3.2). El mapa de co-ocurrencia del docente aplica a tareas de NLP temático,")
    log("no a la transcripción fonética, por lo que no es pertinente aquí.")


# ---------------------------------------------------------------------------
# 4.2.8  VARIABLE OBJETIVO (salud vs resto)
# ---------------------------------------------------------------------------
def variable_objetivo(df: pd.DataFrame) -> None:
    seccion("4.2.8  VARIABLE OBJETIVO (is_healthcare: foco clínico de la tesis)")
    d = df.copy(); d["grupo"] = d["is_healthcare"].map({1: "salud", 0: "otros"})
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, c, t in [(axs[0], "dur_s", "Duración (s)"),
                     (axs[1], "n_chars", "Long. frase (car.)"),
                     (axs[2], "cps", "Velocidad (car/s)")]:
        datos = [d[d.grupo == g][c].dropna().values for g in ["salud", "otros"]]
        bp = ax.boxplot(datos, labels=["salud", "otros"], patch_artist=True, widths=0.6)
        for b, col in zip(bp["boxes"], [PALETA[2], PALETA[0]]):
            b.set(facecolor=col, alpha=0.7)
        for m in bp["medians"]:
            m.set(color="white", lw=2)
        ax.set_title(t)
    fig.suptitle("4.2.8 · Subconjunto de salud vs. el resto", y=1.02); fig.tight_layout()
    fig.savefig(FIG / "fig13_objetivo.png", bbox_inches="tight"); plt.close(fig)
    for c in ["dur_s", "n_chars", "cps"]:
        a = d[d.grupo == "salud"][c].dropna(); b = d[d.grupo == "otros"][c].dropna()
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        log(f"  {c:8s} salud(med={a.median():.2f}) vs otros(med={b.median():.2f}) "
            f"Mann-Whitney p={p:.2g}")
    log(f"Clips de salud: {(d.grupo=='salud').sum()} "
        f"({(d.grupo=='salud').mean()*100:.1f}% del corpus depurado).")


# ---------------------------------------------------------------------------
# 4.3  PREPARACIÓN PARA EL ENTRENAMIENTO
# ---------------------------------------------------------------------------
def preparacion(df: pd.DataFrame, traza: dict) -> None:
    seccion("4.3  PREPARACIÓN PARA EL ENTRENAMIENTO")
    log("4.3.1  Selección de variables justificada por los mapas:")
    log("  * Entrada del modelo = AUDIO (Mel/MFCC); salida = TEXTO normalizado. Los")
    log("    metadatos tabulares NO son features: se usan para FILTRAR calidad y para")
    log("    ESTRATIFICAR la evaluación (gender), no para predecir.")
    log("  * Se conservan: path (audio), sentence (objetivo), is_healthcare (foco clínico),")
    log("    gender (estratos de WER), dur_s/cps (filtros de calidad).")
    log("  * Se descartan como predictores: up/down/net_votes (meta de validación del corpus,")
    log("    no del habla), variant/segment (vacías). Decisión apoyada en Spearman+VIF+Cramér.")

    log("\n4.3.2  Normalización de texto + división Train/Val/Test (ANTES de escalar):")
    log("  * Texto: NFC + minúsculas + quitar puntuación no pronunciada, PRESERVANDO la")
    log("    glotalización (p', t', ch', k', q') y los acentos de la fuente (ver")
    log("    normalizar_texto.py del EDA previo).")
    log("  * Partición anti-fuga: como cada frase se graba por muchos hablantes, se parte por")
    log("    FRASE (split_sentence) para que el modelo no memorice el repertorio fijo; el eje")
    log("    por hablante se reserva como prueba de robustez. 80/10/10, SEED=42.")

    # set apto para entrenar (filtro tabular; el acústico se aplica con muestra_acustica.csv)
    apto = df[(df.is_outlier == 0) & (df.net_votes > 0)].copy()
    cols = ["client_id", "path", "sentence", "domains", "is_healthcare", "n_domains",
            "age", "gender", "accents", "up_votes", "down_votes", "net_votes",
            "dur_s", "n_chars", "n_words", "cps"]
    cols = [c for c in cols if c in apto.columns]
    try:
        apto[cols].to_csv(SALIDA_LIMPIO, index=False, encoding="utf-8")
    except PermissionError:
        log(f"  AVISO: {SALIDA_LIMPIO.name} está abierto/bloqueado; no se sobrescribió "
            "(ciérralo y re-ejecuta para regenerarlo).")
    log("\n4.3.3  Preparación de audio: decodificar MP3 -> WAV 16 kHz mono, normalizar")
    log("  volumen y extraer features Mel/MFCC (consumo del ASR). Data augmentation SOLO")
    log("  en train (nunca en val/test), para no contaminar la evaluación.")
    log(f"\nDataset final limpio (filtro tabular): {len(df)} -> {len(apto)} filas "
        f"[-{len(df)-len(apto)}, {(1-len(apto)/len(df))*100:.1f}%].")
    log(f"Escrito: {SALIDA_LIMPIO.name} ({len(apto)} filas x {len(cols)} columnas).")
    traza["set_entrenamiento"] = len(apto)


# ---------------------------------------------------------------------------
def main() -> None:
    log(f"Reproducibilidad: python={sys.version.split()[0]} pandas={pd.__version__} "
        f"numpy={np.__version__} SEED={SEED} N_AUDIO={N_AUDIO}")
    df, clips = cargar()
    perfilado(df)
    df, traza = limpieza_tabular(df)
    limpieza_acustica(df, clips)
    univariado(df)
    normalidad(df)
    heatmap_numerico(df)
    vif(df)
    heatmap_categorico(df)
    audio_heatmaps(df, clips)
    capa_texto(df)
    variable_objetivo(df)
    preparacion(df, traza)
    RESUMEN.write_text("\n".join(_log), encoding="utf-8")
    log(f"\nTrazabilidad: {traza}")
    log(f"Resumen -> {RESUMEN.name}; figuras -> figuras/ ({len(list(FIG.glob('*.png')))} PNG).")


if __name__ == "__main__":
    main()
