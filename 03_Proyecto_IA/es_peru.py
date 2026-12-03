"""
es_peru.py — Normalizacion rapida de espanol peninsular (Espana) a espanol del Peru.

NLLB-200 tiene un unico espanol generico (spa_Latn) con sesgo PENINSULAR: a veces
usa 'vosotros/os', formas verbales en '-ais' y lexico de Espana. Este modulo
reescribe los marcadores mas frecuentes al registro latinoamericano/peruano, para
que el texto (y la voz que se sintetiza a partir de el) suene local.

Es un PARCHE HEURISTICO y CONSERVADOR para la demo (prefiere no tocar antes que
equivocarse), no un traductor de dialectos. La solucion de fondo (tesis) es afinar
el traductor con un corpus de espanol peruano.

Uso:
    from es_peru import aperuanizar
    texto_pe = aperuanizar("en el dia en que os llamamos")   # -> "...en que los llamamos"
"""

import re

# --- Formas verbales de 2a persona plural (vosotros) -> ustedes (3a plural) ---
# Lista EXPLICITA (no reglas ciegas) para no romper palabras parecidas. Incluye
# presentes irregulares, imperativos y algun futuro frecuente en consulta.
_VERBOS = {
    # presente
    "sois": "son", "vais": "van", "estáis": "están", "habéis": "han",
    "tenéis": "tienen", "venís": "vienen", "decís": "dicen", "hacéis": "hacen",
    "podéis": "pueden", "queréis": "quieren", "sabéis": "saben", "veis": "ven",
    "dais": "dan", "oís": "oyen", "sentís": "sienten", "dormís": "duermen",
    "coméis": "comen", "bebéis": "beben", "vivís": "viven", "tomáis": "toman",
    "respiráis": "respiran", "sufrís": "sufren", "necesitáis": "necesitan",
    # imperativo (vosotros) -> ustedes
    "tomad": "tomen", "venid": "vengan", "mirad": "miren", "respirad": "respiren",
    "volved": "vuelvan", "esperad": "esperen", "sentaos": "siéntense",
    "decidme": "díganme", "abrid": "abran", "tumbaos": "recuéstense",
    # futuro
    "seréis": "serán", "iréis": "irán", "tendréis": "tendrán", "estaréis": "estarán",
}

# --- Pronombres, posesivos y lexico frecuente Espana -> Peru ---
_PALABRAS = {
    "vosotros": "ustedes", "vosotras": "ustedes",
    "os": "los",                      # clitico: "os llamamos" -> "los llamamos"
    "vuestro": "su", "vuestra": "su", "vuestros": "sus", "vuestras": "sus",
    "coger": "tomar",
    "ordenador": "computadora", "móvil": "celular", "movil": "celular",
    "zumo": "jugo", "gafas": "lentes", "vale": "está bien", "patata": "papa",
}


def _preservando_mayuscula(reemplazo):
    """Crea un reemplazo que conserva la mayuscula inicial de la palabra original."""
    def f(m):
        original = m.group(0)
        r = reemplazo
        if original[:1].isupper():
            r = r[:1].upper() + r[1:]
        return r
    return f


def aperuanizar(texto):
    """Reescribe los marcadores peninsulares mas comunes al espanol del Peru."""
    if not texto:
        return texto
    out = texto

    # 1) Verbos de vosotros (lista explicita, seguro).
    for es, pe in _VERBOS.items():
        out = re.sub(rf"\b{es}\b", _preservando_mayuscula(pe), out, flags=re.IGNORECASE)

    # 2) Pronombres, posesivos y lexico (palabra completa).
    for es, pe in _PALABRAS.items():
        out = re.sub(rf"\b{re.escape(es)}\b", _preservando_mayuscula(pe), out,
                     flags=re.IGNORECASE)

    # 3) Unica regla general SEGURA: presente de -ar en 2a plural  -ais -> -an
    #    (p. ej. 'trabajais'->'trabajan'). No colisiona con sustantivos (p. ej.
    #    'pais' lleva la tilde en la i: 'país', no 'áis').
    out = re.sub(r"\b(\w+?)áis\b", r"\1an", out, flags=re.IGNORECASE)

    return re.sub(r"\s+", " ", out).strip()


if __name__ == "__main__":
    # Pruebas: debe CAMBIAR los marcadores peninsulares y NO tocar palabras normales.
    cambia = [
        "con quienes trabajamos en el día en que os llamamos",
        "¿Tenéis fiebre? Tomad esta pastilla y venid mañana.",
        "Vuestro ordenador y vuestras gafas están aquí.",
        "¿Dónde trabajáis vosotros?",
    ]
    intacto = "La salud en esta ciudad es una verdad para usted a su edad."
    for e in cambia:
        print(f"ES: {e}\nPE: {aperuanizar(e)}\n")
    print("INTACTO (no debe cambiar):")
    print(f"  {aperuanizar(intacto)}")
