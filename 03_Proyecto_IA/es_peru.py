"""
es_peru.py — Normalizacion rapida de espanol peninsular (Espana) a espanol del Peru.

NLLB-200 tiene un unico espanol generico (spa_Latn) con sesgo PENINSULAR: a veces
usa 'vosotros/os', formas verbales en '-ais/-eis' y lexico de Espana. Este modulo
reescribe los marcadores mas frecuentes al registro latinoamericano/peruano, para
que el texto (y la voz que se sintetiza a partir de el) suene local. Incluye lexico
de SALUD (el dominio de la tesis): 'jeringuilla'->'jeringa', 'tirita'->'curita', etc.

Es un PARCHE HEURISTICO y CONSERVADOR para la demo (prefiere no tocar antes que
equivocarse): solo reescribe lo que es inequivoco. Por SEGURIDAD CLINICA se omiten
terminos ambiguos cuyo cambio podria alterar el sentido medico (p. ej. 'constipado',
que en Espana es 'resfriado' y en America 'estrenido'). No es un traductor de
dialectos; la solucion de fondo (tesis) es afinar el traductor con un corpus de
espanol peruano.

Orden de reescritura (importa): (0) reflexivos 'os+verbo' -> 'se+verbo'; (1) verbos
de vosotros; (2) pronombres/lexico general; (3) lexico de salud; (4) regla -ais->-an.
Las entradas CON articulo van antes que el lema suelto para cuidar el genero
('la escayola' -> 'el yeso', no 'la yeso').

Uso:
    from es_peru import aperuanizar
    texto_pe = aperuanizar("en el dia en que os llamamos")   # -> "...en que los llamamos"
"""

import re

# --- (0) Reflexivos: 'os + verbo' -> 'se + verbo' (3a plural) ---
# Se procesan PRIMERO para no confundir el clitico reflexivo 'os' con el 'os'
# objeto ('os llamamos' -> 'los llamamos'), que se trata despues.
_REFLEXIVOS = {
    "os sentís": "se sienten", "os encontráis": "se encuentran",
    "os ponéis": "se ponen", "os tomáis": "se toman", "os laváis": "se lavan",
    "os sentáis": "se sientan", "os acostáis": "se acuestan",
    "os quedáis": "se quedan", "os vestís": "se visten", "os medís": "se miden",
    "os pondréis": "se pondrán", "os sentiréis": "se sentirán",
    "os encontraréis": "se encontrarán", "os tumbáis": "se recuestan",
}

# --- (1) Formas de 2a persona plural (vosotros) -> ustedes (3a plural) ---
# Lista EXPLICITA (no reglas ciegas) para no romper palabras parecidas. Cubre
# presente, subjuntivo, imperativo y futuro frecuentes en una consulta medica.
_VERBOS = {
    # presente indicativo
    "sois": "son", "vais": "van", "estáis": "están", "habéis": "han",
    "tenéis": "tienen", "venís": "vienen", "decís": "dicen", "hacéis": "hacen",
    "podéis": "pueden", "queréis": "quieren", "sabéis": "saben", "veis": "ven",
    "dais": "dan", "oís": "oyen", "sentís": "sienten", "dormís": "duermen",
    "coméis": "comen", "bebéis": "beben", "vivís": "viven", "tomáis": "toman",
    "respiráis": "respiran", "sufrís": "sufren", "necesitáis": "necesitan",
    "debéis": "deben", "soléis": "suelen", "escribís": "escriben", "medís": "miden",
    "pedís": "piden", "seguís": "siguen", "conseguís": "consiguen",
    "notáis": "notan", "tragáis": "tragan",
    # subjuntivo presente (frecuente en indicaciones y condicionales)
    "toméis": "tomen", "vengáis": "vengan", "hagáis": "hagan", "estéis": "estén",
    "seáis": "sean", "tengáis": "tengan", "pongáis": "pongan", "sintáis": "sientan",
    "podáis": "puedan", "queráis": "quieran", "sepáis": "sepan", "deis": "den",
    "déis": "den", "cojáis": "tomen", "bebáis": "beban", "durmáis": "duerman",
    # imperativo (vosotros) -> ustedes
    "tomad": "tomen", "venid": "vengan", "mirad": "miren", "respirad": "respiren",
    "volved": "vuelvan", "esperad": "esperen", "sentaos": "siéntense",
    "decidme": "díganme", "abrid": "abran", "tumbaos": "recuéstense",
    "descansad": "descansen", "quedaos": "quédense", "poneos": "pónganse",
    "echaos": "échense", "tomaos": "tómense", "acudid": "acudan", "llamad": "llamen",
    "traed": "traigan", "bebed": "beban", "masticad": "mastiquen",
    "aguantad": "aguanten", "avisad": "avisen", "tragad": "traguen",
    "soltad": "suelten", "quitaos": "quítense", "sujetad": "sujeten",
    "apretad": "aprieten",
    # futuro (incluye irregulares frecuentes)
    "seréis": "serán", "iréis": "irán", "tendréis": "tendrán", "estaréis": "estarán",
    "podréis": "podrán", "haréis": "harán", "vendréis": "vendrán",
    "deberéis": "deberán", "tomaréis": "tomarán", "sentiréis": "sentirán",
    "necesitaréis": "necesitarán", "pondréis": "pondrán", "volveréis": "volverán",
    "saldréis": "saldrán", "diréis": "dirán", "querréis": "querrán",
    "sabréis": "sabrán",
}

# --- (2) Pronombres, posesivos y lexico general Espana -> Peru ---
# Las claves CON articulo van ANTES del lema suelto (cuidan el genero al cambiarlo).
_PALABRAS = {
    "vosotros": "ustedes", "vosotras": "ustedes",
    "vuestro": "su", "vuestra": "su", "vuestros": "sus", "vuestras": "sus",
    "os": "los",                      # clitico objeto: "os llamamos" -> "los llamamos"
    # cambia de genero -> primero con articulo
    "el ordenador": "la computadora", "un ordenador": "una computadora",
    "ordenador": "computadora",
    "las gafas": "los lentes", "unas gafas": "unos lentes", "gafas": "lentes",
    # mismo genero / invariable
    "coger": "tomar", "deprisa": "rápido", "enseguida": "en seguida",
    "móvil": "celular", "movil": "celular",
    "zumo": "jugo", "vale": "está bien", "patata": "papa",
    "coche": "carro", "autobús": "bus", "conducir": "manejar",
    "nevera": "refrigeradora", "fontanero": "gasfitero",
}

# --- (3) Lexico de SALUD (dominio de la tesis) Espana -> Peru ---
# Solo terminos INEQUIVOCOS: se omiten ambiguos con riesgo clinico (constipado,
# empaste, ambulatorio...) para no alterar el sentido medico.
_SALUD = {
    "jeringuilla": "jeringa", "jeringuillas": "jeringas",
    "tirita": "curita", "tiritas": "curitas",
    # escayola (f) -> yeso (m): primero con articulo para cuidar el genero
    "la escayola": "el yeso", "una escayola": "un yeso",
    "escayola": "yeso", "escayolas": "yesos",
    "urgencias": "emergencias",
    "chepa": "joroba", "flemón": "absceso", "fisio": "fisioterapia",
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


def _aplicar(out, tabla):
    """Reescribe cada clave de la tabla como palabra/frase completa (case-insensitive)."""
    for es, pe in tabla.items():
        out = re.sub(rf"\b{re.escape(es)}\b", _preservando_mayuscula(pe), out,
                     flags=re.IGNORECASE)
    return out


def aperuanizar(texto):
    """Reescribe los marcadores peninsulares mas comunes al espanol del Peru."""
    if not texto:
        return texto
    out = texto
    out = _aplicar(out, _REFLEXIVOS)   # 0) 'os+verbo' reflexivo -> 'se+verbo'
    out = _aplicar(out, _VERBOS)       # 1) verbos de vosotros
    out = _aplicar(out, _PALABRAS)     # 2) pronombres y lexico general
    out = _aplicar(out, _SALUD)        # 3) lexico de salud
    # 4) Regla general SEGURA: presente de -ar en 2a plural  -ais -> -an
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
        "Necesito una jeringuilla y una tirita para la herida.",
        "Si os sentís mal, acudid a urgencias y llamad al médico.",
        "Cuando toméis el jarabe, descansad y bebed agua.",
        "Os pondréis la escayola y volveréis en una semana.",
        "El ordenador está junto a las gafas.",
    ]
    intacto = ("La salud en esta ciudad es una verdad para usted a su edad; "
               "el país y el maíz y el anís no cambian, ni la jeringa ni la curita.")
    for e in cambia:
        print(f"ES: {e}\nPE: {aperuanizar(e)}\n")
    print("INTACTO (no debe cambiar nada peligroso):")
    print(f"  {aperuanizar(intacto)}")
