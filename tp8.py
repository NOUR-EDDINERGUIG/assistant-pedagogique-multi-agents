"""

Usage :
  python tp8.py              -> chat dans le terminal (le LLM choisit et enchaîne les outils)
                                ('/add chemin/cours_DL.txt' ajoute un document de cours, '/docs' les liste)
  streamlit run app.py       -> interface web
Configuration : fichier .env (LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, ...). La clé est OBLIGATOIRE.
"""
import os, re, json, math, time, difflib, unicodedata
from collections import Counter
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()                                   # lit le fichier .env
BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "docs"                    # documents de cours ajoutés (txt / md / pdf)
DOCS_DIR.mkdir(exist_ok=True)

MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
_client = None
_last_call = 0.0

TOOL_PARSE_ERRORS = ("parsing failed", "failed_generation", "tool_use_failed",
                     "failed to call a function", "could not be parsed")


# ======================================================================
# 1. CLIENT LLM (tout vient du .env : clé, modèle, URL)
# ======================================================================
STATS = {"llm_calls": 0}        # compteur d'appels LLM réussis (comparaison mono-agent / multi-agents)


def llm(messages, tools=None, model=None):
    """Appelle le LLM (avec reprises) et retourne l'objet message (.content, .tool_calls)."""
    global _client, _last_call
    if _client is None:
        key = os.getenv("LLM_API_KEY")
        if not key:
            raise RuntimeError("LLM_API_KEY absent : renseignez le fichier .env.")
        _client = OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL") or None,
                         max_retries=0, timeout=60)
    model = model or MODEL
    kw = dict(model=model, messages=messages, temperature=TEMPERATURE)
    if tools:
        kw["tools"] = tools
    effort = os.getenv("LLM_REASONING_EFFORT")
    if effort and "gpt-oss" in model:
        kw["extra_body"] = {"reasoning_effort": effort}
    retries = int(os.getenv("LLM_RETRIES", "5"))
    gap = float(os.getenv("LLM_MIN_INTERVAL", "0"))
    tool_fails = 0
    for attempt in range(retries + 1):
        pause = gap - (time.time() - _last_call)
        if pause > 0:
            time.sleep(pause)
        _last_call = time.time()
        try:
            msg = _client.chat.completions.create(**kw).choices[0].message
            STATS["llm_calls"] += 1
            return msg
        except Exception as e:
            txt = str(e).lower()
            if getattr(e, "status_code", None) == 429 or "rate limit" in txt:
                if "tokens per day" in txt or "(tpd)" in txt:
                    raise RuntimeError("Quota journalier de tokens épuisé pour ce modèle. "
                                       "Changez LLM_MODEL dans .env ou attendez la réinitialisation.") from e
                wait = min(30, 3 * (attempt + 1))
                print(f"[LLM] limite de débit (429), attente {wait}s, tentative {attempt + 1}/{retries}", flush=True)
                time.sleep(wait)
                continue
            if "parallel_tool_calls" in txt and "parallel_tool_calls" in kw:       # paramètre refusé par le fournisseur
                kw.pop("parallel_tool_calls")
                continue
            if tools and any(m in txt for m in TOOL_PARSE_ERRORS):                 # appel d'outil mal formé (Groq / gpt-oss)
                tool_fails += 1
                if tool_fails > 4:
                    raise
                kw["temperature"] = min(0.6, 0.2 * tool_fails)    # à T=0, la même erreur reviendrait à l'identique
                if tool_fails >= 2:
                    kw["parallel_tool_calls"] = False             # un seul appel d'outil à la fois = plus fiable
                time.sleep(1)
                continue
            raise
    raise RuntimeError("Le fournisseur LLM n'a pas répondu après plusieurs tentatives.")


# ======================================================================
# 2. UTILITAIRE (normalisation de texte)
# ======================================================================
def norm(t):
    """Minuscules sans accents (comparaison tolérante des noms de cours et de jours)."""
    t = unicodedata.normalize("NFD", str(t).lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


# ======================================================================
# 2b. DOCUMENTS DE COURS AJOUTÉS (DL, ML, IA agentique...) : découpage + recherche BM25
# ======================================================================
STOP = set("le la les un une des de du d l et ou en a au aux ce ces est sont que qui quoi quel quelle quels quelles "
           "pour par sur dans il elle je tu nous vous on mon ma mes ton ta son sa ne pas plus se si y the of to is "
           " suis c n j m t s".split())
SYN = {
    "heure": "horaire",
    "lieu": "salle",
    "rendre": "depot",
    "rendu": "depot",
    "deposer": "depot",
    "note": "evaluation",
    "notation": "evaluation",
    "ponderation": "evaluation",
    "controle": "evaluation",
    "agentic": "agentique",
    "agent": "agentique",
    "ai": "ia",
    "intelligence": "ia"
}  
CHUNK_CHARS = 1200      # taille maximale d'un passage : un long cours est découpé en plusieurs passages


def tok(t):
    out = []
    for w in re.findall(r"[a-z0-9]+", norm(t)):
        if w in STOP or len(w) < 2:
            continue
        if len(w) > 4 and w.endswith("s"):
            w = w[:-1]
        out.append(SYN.get(w, w))
    return out


def _split_long(text):
    """Découpe un texte long en blocs d'environ CHUNK_CHARS caractères, en coupant entre paragraphes."""
    parts, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        while len(para) > CHUNK_CHARS * 1.5:                    # paragraphe géant : coupe sur une fin de phrase
            cut = para.rfind(". ", 0, CHUNK_CHARS)
            cut = cut + 1 if cut > 200 else CHUNK_CHARS
            parts.append(para[:cut].strip())
            para = para[cut:]
        if cur and len(cur) + len(para) > CHUNK_CHARS:
            parts.append(cur.strip())
            cur = ""
        cur += para + "\n\n"
    if cur.strip():
        parts.append(cur.strip())
    return [p for p in parts if p]


def load_docs(folder=DOCS_DIR):
    """Charge les .txt et .md ; chaque section '## ' devient un passage (les longues sections sont redécoupées)."""
    chunks = []
    for p in sorted(list(Path(folder).glob("*.txt")) + list(Path(folder).glob("*.md"))):
        head, *sections = re.split(r"\n(?=## )", p.read_text(encoding="utf-8", errors="replace"))
        meta = {k.strip().lower(): v.strip() for k, v in re.findall(r"^([A-Za-z_]+)\s*:\s*(.+)$", head, re.M)}
        if not sections:                                            # fichier sans '## ' : tout le texte est découpé
            sections = [f"## {p.stem}\n{head}"]
        for s in sections:
            title, _, body = s.partition("\n")
            title = title.lstrip("# ").strip()
            pieces = _split_long(body) if len(body) > CHUNK_CHARS * 1.5 else [body]
            for k, piece in enumerate(pieces, 1):
                chunks.append({
                    "doc": p.name,
                    "version": meta.get("version", "1"),
                    "date": meta.get("date", "?"),
                    "statut": meta.get("statut", "valide"),
                    "section": title if len(pieces) == 1 else f"{title} (partie {k}/{len(pieces)})",
                    "text": piece.strip(),
                    "titre": meta.get("titre", ""),
                })
    return chunks


class KnowledgeBase:
    """Index BM25 des passages : retrouve les passages les plus proches d'une question."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.toks = [self.tokens(c) for c in chunks]
        self.N = len(chunks)
        self.avg = sum(map(len, self.toks)) / max(1, self.N)
        self.df = Counter()
        for t in self.toks:
            self.df.update(set(t))

    @staticmethod
    def tokens(c):
        return tok(Path(c["doc"]).stem.replace("_", " ") + " " + c.get("titre", "") + " "
               + c["section"] + " " + c["text"])

    def _score(self, q, i, k1=1.5, b=0.75):
        tf, L, s = Counter(self.toks[i]), len(self.toks[i]), 0.0
        for w in set(q):
            if w in tf:
                idf = math.log(1 + (self.N - self.df[w] + 0.5) / (self.df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * L / self.avg))
        return s

    def search(self, query, k=4, min_score=0.1):
        q = tok(query)
        scored = sorted(((self._score(q, i), c) for i, c in enumerate(self.chunks)), key=lambda x: -x[0])
        return [c for s, c in scored if s >= min_score and c["statut"] != "obsolète"][:k]


_KB = None


def reload_docs():
    """(Re)charge le dossier docs/ : appelé au démarrage et après chaque ajout de document."""
    global _KB
    _KB = KnowledgeBase(load_docs())
    return len(_KB.chunks)


def list_docs():
    """Noms des documents actuellement chargés."""
    if _KB is None:
        reload_docs()
    return sorted({c["doc"] for c in _KB.chunks})


def _slug(name):
    return re.sub(r"[^a-z0-9_-]+", "_", norm(name).strip()).strip("_") or "document"


def extract_text(filename, data):
    """Texte d'un fichier ajouté (bytes) : .txt / .md, ou .pdf si la bibliothèque pypdf est installée."""
    if filename.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader
            import io
            return "\n\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
        except ImportError:
            raise RuntimeError("Lecture des PDF indisponible : installez pypdf (pip install pypdf) ou ajoutez un .txt/.md.")
    return data.decode("utf-8", errors="replace")


def add_document(name, text):
    """Ajoute un document au dossier docs/ (cours de DL, ML, IA agentique...) et le rend consultable immédiatement."""
    if not text or not text.strip():
        raise ValueError("Document vide.")
    stem = _slug(Path(name).stem)
    if "## " not in text:       # le moteur découpe par sections « ## Titre » : on en ajoute une (puis découpage auto)
        text = f"titre: {name}\nversion: 1\nstatut: valide\n\n## {Path(name).stem}\n{text}"
    path = DOCS_DIR / f"{stem}.txt"
    path.write_text(text, encoding="utf-8")
    reload_docs()
    return path.name


# ======================================================================
# DONNÉES DU TP
# ======================================================================
courses = {
    "AI Agentic": {"sessions": 6, "hours_per_session": 3, "level": "Master"},
    "Machine Learning": {"sessions": 8, "hours_per_session": 2, "level": "Master"},
    "Deep Learning": {"sessions": 5, "hours_per_session": 3, "level": "Master"},
}

schedule = [
    {"course": "AI Agentic", "day": "Monday", "start": 9, "end": 12},
    {"course": "Machine Learning", "day": "Monday", "start": 10, "end": 12},
    {"course": "Deep Learning", "day": "Tuesday", "start": 14, "end": 17},
]


MAX_ITER = 20   # garde-fou : nombre maximal d appels d outils par demande (le rapport global en utilise 13)



def _ok(data):
    return {"ok": True, "data": data}


def _err(msg, **extra):
    return {"ok": False, "error": msg, **extra}



# ----------------------------------------------------------------------
def course_search(name):
    """Course_Search : infos d'un cours à partir de son nom ('*' = liste des cours disponibles)."""
    if not isinstance(name, str) or not name.strip():
        return _err("Nom de cours vide.", suggestions=list(courses))
    key = norm(name).strip()
    if key in {"*", "all", "tous"}:
        return _ok({"courses": list(courses)})
    for n, info in courses.items():
        if norm(n) == key:
            return _ok({"name": n, **info})
    close = difflib.get_close_matches(key, [norm(n) for n in courses], n=3, cutoff=0.5)
    suggestions = [n for n in courses if norm(n) in close] or list(courses)
    return _err(f"Cours « {name.strip()} » introuvable.", suggestions=suggestions)


SUPPORTED_OPS = ["add", "multiply", "divide"]
OP_ALIASES = {"addition": "add", "+": "add", "multiplication": "multiply", "*": "multiply", "x": "multiply",
              "division": "divide", "/": "divide"}


def calculator(operation, a, b):
    """Calculator : addition, multiplication, division."""
    op = str(operation).strip().lower()
    op = OP_ALIASES.get(op, op)
    if op not in SUPPORTED_OPS:
        return _err(f"Opération non prise en charge : « {operation} ».", supported=SUPPORTED_OPS)
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return _err(f"Opérandes non numériques : a={a!r}, b={b!r}.")
    if op == "divide" and b == 0:
        return _err("Division par zéro impossible.")
    r = a + b if op == "add" else a * b if op == "multiply" else a / b
    return _ok(int(r) if r == int(r) else round(r, 4))


DAYS = {"monday": "Monday", "lundi": "Monday", "tuesday": "Tuesday", "mardi": "Tuesday",
        "wednesday": "Wednesday", "mercredi": "Wednesday", "thursday": "Thursday", "jeudi": "Thursday",
        "friday": "Friday", "vendredi": "Friday", "saturday": "Saturday", "samedi": "Saturday",
        "sunday": "Sunday", "dimanche": "Sunday"}


def schedule_checker(day):
    """Schedule_Checker : chevauchements entre les cours d'une journée.
    Deux créneaux se chevauchent si a.start < b.end ET b.start < a.end (9-12 / 12-14 : pas de conflit)."""
    d = DAYS.get(norm(str(day)).strip())
    if not d:
        return _err(f"Jour inconnu : « {day} ».", supported=sorted(set(DAYS.values())))
    slots = [s for s in schedule if s["day"] == d]
    conflicts = []
    for i in range(len(slots)):
        for j in range(i + 1, len(slots)):
            a, b = slots[i], slots[j]
            if a["start"] < b["end"] and b["start"] < a["end"]:
                conflicts.append({"course_a": a["course"], "course_b": b["course"],
                                  "overlap": [max(a["start"], b["start"]), min(a["end"], b["end"])]})
    return _ok({"day": d, "sessions": len(slots), "conflicts": conflicts})


def report_generator(results):
    """Report_Generator : rapport Markdown à partir des résultats déjà obtenus.
    Clés reconnues : courses {nom: {sessions, hours_per_session, hours}}, total_hours,
    conflicts {jour: [conflits]}, errors [messages]."""
    if not isinstance(results, dict) or not results:
        return _err("Aucun résultat à présenter : le rapport est vide.")
    L = ["# Rapport pédagogique - Master", ""]
    cs = results.get("courses")
    if isinstance(cs, dict):    # on recoupe avec la base : évite qu'une valeur mal recopiée par le LLM fausse le rapport
        fixed = {}
        for n, i in cs.items():
            key = next((c for c in courses if norm(c) == norm(n)), None)
            d = courses.get(key)
            fixed[key or n] = ({"sessions": d["sessions"], "hours_per_session": d["hours_per_session"],
                                "hours": d["sessions"] * d["hours_per_session"]} if d else i)
        cs = results["courses"] = fixed
        if all(isinstance(i.get("hours"), (int, float)) for i in cs.values()):
            results["total_hours"] = sum(i["hours"] for i in cs.values())
    if cs:
        L += ["## Volume horaire des cours", "", "| Cours | Séances | Heures/séance | Volume (h) |", "|---|---|---|---|"]
        L += [f"| {n} | {i.get('sessions', '?')} | {i.get('hours_per_session', '?')} | {i.get('hours', '?')} |"
              for n, i in cs.items()]
        if results.get("total_hours") is not None:
            L += ["", f"**Volume horaire total : {results['total_hours']} h**"]
        L.append("")
    cf = results.get("conflicts")
    if cf:
        L += ["## Conflits d'emploi du temps", ""]
        for day, lst in cf.items():
            if not lst:
                L.append(f"- {day} : aucun conflit.")
            for c in lst:
                L.append(f"- {day} : ⚠️ {c['course_a']} / {c['course_b']} se chevauchent de "
                         f"{c['overlap'][0]}h à {c['overlap'][1]}h.")
        L.append("")
    if results.get("errors"):
        L += ["## Points à vérifier", ""] + [f"- {e}" for e in results["errors"]] + [""]
    if len(L) <= 2:
        return _err("Résultats sans clé exploitable (courses, total_hours, conflicts, errors).")
    return _ok("\n".join(L).strip())


# --- 5e outil (extension) : questions sur les documents de cours ajoutés ---

def course_docs_search(query, k=8):
    """Recherche les passages pertinents dans les documents de cours."""
    if not isinstance(query, str) or not query.strip():
        return _err("Question vide.")

    if _KB is None:
        reload_docs()

    # Recherche BM25 avec un seuil moins strict
    hits = _KB.search(query, k=max(1, int(k)), min_score=0.3)

    # Mots peu utiles pour mesurer la pertinence
    ignored = {
        "comment", "combien", "quand", "donne", "donner", "moi",
        "fait", "faire", "peux", "veux", "explique", "expliquer",
        "dis", "cours", "cour", "information", "informations",
        "donnee", "donnees", "disponible", "document", "documents",
        "support", "supports", "module", "detail", "details",
        "partir", "precisant", "preciser", "source", "sources",
        "trouve", "chercher", "recherche", "rechercher"
    }

    qt = set(tok(query)) - ignored

    # Filtrage uniquement si la question contient des mots significatifs
    if qt and hits:
        best = max(
            len(qt & set(KnowledgeBase.tokens(c))) / len(qt)
            for c in hits
        )

        # Seuil plus souple qu'avant : 0.5
        if best < 0.25:
            hits = []

    if not hits:
        return _err(
            "Aucun passage pertinent trouvé dans les documents de cours."
        )

    return _ok([
        {
            "doc": c["doc"],
            "section": c["section"],
            "version": c["version"],
            "statut": c["statut"],
            "date": c["date"],
            "text": c["text"]
        }
        for c in hits
    ])



TOOLS = {
    "Course_Search": {
        "description": "Recherche les informations d'un cours (séances, heures par séance, niveau) à partir de son nom. "
                       "Le nom '*' retourne la liste des cours disponibles.",
        "parameters": {"name": {"type": "string", "description": "nom du cours, ex. 'AI Agentic', ou '*' pour tout lister"}},
        "returns": "object : {ok, data:{name, sessions, hours_per_session, level}} ou {ok:false, error, suggestions}",
        "keywords": ["cours", "course", "info", "recherche", "chercher", "niveau", "seance", "session"],
        "function": course_search,
    },
    "Calculator": {
        "description": "Effectue une opération arithmétique : add, multiply ou divide.",
        "parameters": {"operation": {"type": "string", "description": "add | multiply | divide", "enum": SUPPORTED_OPS},
                       "a": {"type": "number", "description": "premier opérande"},
                       "b": {"type": "number", "description": "second opérande"}},
        "returns": "object : {ok, data: nombre} ou {ok:false, error}",
        "keywords": ["calcul", "calculer", "somme", "total", "addition", "multiplication", "division", "volume", "heure"],
        "function": calculator,
    },
    "Schedule_Checker": {
        "description": "Détecte les chevauchements horaires entre les cours d'une journée donnée de l'emploi du temps.",
        "parameters": {"day": {"type": "string", "description": "jour de la semaine, ex. 'Monday' ou 'lundi'"}},
        "returns": "object : {ok, data:{day, sessions, conflicts:[{course_a, course_b, overlap}]}} ou {ok:false, error}",
        "keywords": ["conflit", "chevauchement", "emploi du temps", "planning", "jour", "lundi", "mardi", "overlap", "schedule"],
        "function": schedule_checker,
    },
    "Report_Generator": {
        "description": "Génère un rapport Markdown synthétique à partir des résultats déjà obtenus par les autres outils.",
        "parameters": {"results": {"type": "object", "description": "résultats déjà obtenus par les autres outils",
                                   "properties": {
                                       "courses": {"type": "object", "description": "{nom du cours: {sessions, hours_per_session, hours}}"},
                                       "total_hours": {"type": "number", "description": "volume horaire total"},
                                       "conflicts": {"type": "object", "description": "{jour: [{course_a, course_b, overlap:[début, fin]}]}"},
                                       "errors": {"type": "array", "items": {"type": "string"}, "description": "messages d'erreur"}}}},
        "returns": "object : {ok, data: texte Markdown} ou {ok:false, error}",
        "keywords": ["rapport", "report", "synthese", "global", "resume", "bilan"],
        "function": report_generator,
    },
    "Course_Docs_Search": {
        "description": "Recherche dans les documents de cours ajoutés (cours de DL, ML, IA agentique, etc.) les passages "
                       "qui répondent à une question sur le contenu d'un cours (définition, notion, explication).",
        "parameters": {"query": {"type": "string", "description": "question ou mots-clés, ex. 'rétropropagation du gradient'"}},
        "returns": "object : {ok, data:[{doc, section, text}]} ou {ok:false, error}",
        "keywords": ["definition", "explique", "expliquer", "qu'est-ce", "notion", "document", "support", "contenu",
                     "dl", "ml", "deep", "machine", "agentic", "agentique", "cours de"],
        "function": course_docs_search,
    },
}


def catalog_view():
    """Catalogue sans les fonctions Python (lisible / sérialisable)."""
    return {n: {k: v for k, v in t.items() if k != "function"} for n, t in TOOLS.items()}


def consult_catalog(query, k=2):
    """Structure de consultation : l'agent interroge le catalogue et obtient les outils les plus adaptés."""
    q = norm(query)
    scored = []
    for name, t in TOOLS.items():
        words = t["keywords"] + norm(t["description"]).split()
        score = sum(2 for kw in t["keywords"] if norm(kw) in q) + sum(1 for w in set(words) if len(w) > 5 and w in q)
        if score:
            scored.append((score, name))
    return [n for _, n in sorted(scored, reverse=True)[:k]]


def tools_schema(names=None):
    """Catalogue converti au format function calling (utilisé par l'agent LLM)."""
    out = []
    for name, t in TOOLS.items():
        if names is not None and name not in names:
            continue
        props = {p: {k: v for k, v in spec.items()} for p, spec in t["parameters"].items()}
        for spec in props.values():
            if spec["type"] == "object":
                spec["additionalProperties"] = True
        out.append({"type": "function", "function": {
            "name": name, "description": t["description"],
            "parameters": {"type": "object", "properties": props, "required": list(props)}}})
    return out


def call_tool(name, args):
    """Exécute un outil du catalogue ; toute erreur devient un résultat {ok: False}."""
    if name not in TOOLS:
        return _err(f"Outil inconnu : {name}. Outils disponibles : {list(TOOLS)}")
    try:
        return TOOLS[name]["function"](**args)
    except TypeError as e:
        return _err(f"Arguments invalides pour {name} : {e}")
    except Exception as e:
        return _err(f"Erreur interne de {name} : {e}")


INTENT_TOOLS = {   # Exercice 3 (Q10) : type de demande -> outils nécessaires (dans l'ordre)
    "infos / volume horaire d'un cours": ["Course_Search", "Calculator"],
    "volume horaire total de plusieurs cours": ["Course_Search", "Calculator"],
    "conflits d'une journée": ["Schedule_Checker"],
    "calcul arithmétique simple": ["Calculator"],
    "rapport global (volumes + conflits)": ["Course_Search", "Calculator", "Schedule_Checker", "Report_Generator"],
    "question sur le contenu d'un cours ou d'un document ajouté": ["Course_Docs_Search"],
    "demande ambiguë ou hors périmètre": [],
}
_INTENTS_TXT = "\n".join(f"- {k} : {' -> '.join(v) or 'aucun outil (question de précision / refus poli)'}"
                         for k, v in INTENT_TOOLS.items())

LLM_SYSTEM = """Tu es un assistant pédagogique pour un responsable de formation (Master IA).
Tu disposes d'outils : Course_Search, Calculator, Schedule_Checker, Report_Generator, Course_Docs_Search.

Type de demande -> outils :
{INTENTS}

Règles :
1) n'invente JAMAIS une donnée de cours ou d'emploi du temps : utilise les outils ;
2) tout calcul passe par Calculator (volume d'un cours = Calculator multiply sessions x hours_per_session ;
   total de plusieurs cours = Calculator add, cumulé cours par cours) ;
3) « les trois cours », « tous les cours », « le volume total » = TOUS les cours de la base : ne demande PAS de précision,
   appelle d'abord Course_Search avec name="*" pour connaître la liste, puis chaque cours ;
4) enchaîne les outils si nécessaire et réutilise les résultats précédents ; appelle UN SEUL outil à la fois
   quand un appel dépend du résultat d'un précédent ;
5) si un outil renvoie ok=false, explique l'erreur à l'utilisateur (avec les suggestions) sans inventer de valeur ;
6) si la demande est ambiguë (cours ou jour manquant) ou hors périmètre (sans rapport avec les cours, l'emploi du temps
   ou les documents du module), pose une question de précision ou refuse
   poliment en une phrase, sans appeler d'outil inutile ;
7) pour un rapport global : calcule les volumes (Course_Search + Calculator), cherche les conflits
   (Schedule_Checker pour chaque jour de l'emploi du temps : Monday, Tuesday), puis appelle Report_Generator avec
   results = {courses: {nom: {sessions, hours_per_session, hours}}, total_hours, conflicts: {jour: [conflits]}, errors: []}
   en recopiant EXACTEMENT les valeurs retournées par les outils (ne modifie ni ne devine aucun chiffre),
   et renvoie le rapport Markdown obtenu ;
8) pour une question sur le CONTENU d'un cours (définition, notion, explication, résumé d'un document ajouté en DL, ML,
   IA agentique...), appelle Course_Docs_Search (reformule la question en mots-clés), réponds UNIQUEMENT à partir des
   passages retournés, cite le document et la section, et dis clairement « information absente des documents »
   si rien de pertinent n'est trouvé : n'invente pas de contenu de cours ;
9) évite les appels redondants. Réponds en français."""


class LLMAgent:
    """Agent multi-outils : le LLM décide quels outils appeler (function calling), l'agent les exécute,
    renvoie les résultats au LLM, jusqu'à la réponse finale. Mémoire de conversation + cache d'appels."""

    def __init__(self, max_iter=MAX_ITER, use_cache=True, memory_turns=8, system=None, tool_names=None):
        # system / tool_names : permettent de créer des agents spécialisés (TP9) avec leur propre prompt et
        # un accès limité à certains outils ; sans argument, comportement identique au TP8.
        self.max_iter, self.use_cache, self.memory_turns = max_iter, use_cache, memory_turns
        self.system = system or LLM_SYSTEM.replace("{INTENTS}", _INTENTS_TXT)
        self.tool_names = tool_names
        self.cache = {}         # (outil, arguments) -> résultat : évite les appels redondants dans la session
        self.history = []       # [{"role": "user"/"assistant", "content": ...}] (questions et réponses finales)

    def reset(self):
        self.cache.clear()
        self.history.clear()

    def run(self, question):
        """Retourne (réponse, trace). Lève une exception si le LLM est injoignable (aucun mode de secours)."""
        msgs = [{"role": "system", "content": self.system}] + self.history + [{"role": "user", "content": question}]
        trace = {"question": question, "steps": [], "status": "ok"}
        answer = None
        for _ in range(self.max_iter):
            m = llm(msgs, tools=tools_schema(self.tool_names))
            if not m.tool_calls:
                answer = m.content or ""
                break
            msgs.append({"role": "assistant", "content": m.content or "", "tool_calls": [
                {"id": t.id, "type": "function", "function": {"name": t.function.name, "arguments": t.function.arguments}}
                for t in m.tool_calls]})
            for t in m.tool_calls:
                try:
                    args = json.loads(t.function.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("les arguments doivent être un objet JSON")
                    key, cached = (t.function.name, json.dumps(args, sort_keys=True, ensure_ascii=False)), False
                    if self.use_cache and key in self.cache:
                        res, cached = self.cache[key], True
                    else:
                        if self.tool_names is not None and t.function.name not in self.tool_names:
                            res = _err(f"Outil non autorisé pour cet agent : {t.function.name}.", allowed=list(self.tool_names))
                        else:
                            res = call_tool(t.function.name, args)
                        if self.use_cache:
                            self.cache[key] = res
                except Exception as e:           # arguments mal formés : l'erreur est renvoyée au LLM comme donnée
                    args, res, cached = {}, _err(f"Arguments invalides : {e}"), False
                trace["steps"].append({"i": len(trace["steps"]) + 1, "tool": t.function.name, "args": args,
                                       "result": res, "cached": cached})
                msgs.append({"role": "tool", "tool_call_id": t.id, "content": json.dumps(res, ensure_ascii=False)})
        if answer is None:
            trace["status"] = "limite_iterations"
            msgs.append({"role": "user", "content":
                         "Limite d'appels atteinte : réponds maintenant avec les résultats déjà obtenus."})
            answer = llm(msgs).content or ""
        self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        self.history = self.history[-2 * self.memory_turns:]
        return answer, trace


def fmt_trace(trace):
    lines = []
    for s in trace["steps"]:
        line = f"{s['i']}. {s['tool']}({json.dumps(s['args'], ensure_ascii=False)})" \
               f"{' [cache]' if s['cached'] else ''} -> {json.dumps(s['result'], ensure_ascii=False)}"
        lines.append(line if len(line) < 260 else line[:257] + "...")
    return "\n".join(lines) or "(aucun appel d'outil)"


def tools_used(trace):
    return [s["tool"] for s in trace["steps"]]

# ======================================================================
# MODE CHAT DANS LE TERMINAL
# ======================================================================
def chat_cli():
    agent = LLMAgent()
    print("\n=== Chat TP8 (agent LLM) | 'exit' ou 'quit' pour quitter | '/reset' vide cache et historique | "
          "'/trace' affiche/masque les appels d'outils | '/add chemin' ajoute un cours | '/docs' liste les documents ===\n")
    show_trace = True
    while True:
        try:
            q = input("Toi > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nFin.")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            print("Fin.")
            break
        if q.lower() == "/reset":
            agent.reset()
            print("Cache et historique effacés.\n" + "-" * 60)
            continue
        if q.lower() == "/docs":
            print("Documents chargés : " + (", ".join(list_docs()) or "aucun") + "\n" + "-" * 60)
            continue
        if q.lower().startswith("/add "):
            path = Path(q[5:].strip().strip('"'))
            try:
                nom = add_document(path.name, extract_text(path.name, path.read_bytes()))
                print(f"Document ajouté : {nom} ({len(_KB.chunks)} passages au total). Posez vos questions dessus.\n" + "-" * 60)
            except Exception as e:
                print(f"Impossible d'ajouter le document : {e}\n" + "-" * 60)
            continue
        if q.lower() == "/trace":
            show_trace = not show_trace
            print(f"Affichage des appels d'outils : {'oui' if show_trace else 'non'}\n" + "-" * 60)
            continue
        try:
            ans, tr = agent.run(q)
        except Exception as e:
            print(f"\n[Erreur LLM : {str(e)[:300]}]\nRéessayez la question.\n" + "-" * 60)
            continue
        if show_trace:
            print(f"\n[Outils : {' → '.join(tools_used(tr)) or 'aucun'} | statut : {tr['status']}]\n{fmt_trace(tr)}")
        print(f"\nAgent :\n{ans}\n" + "-" * 60)


if __name__ == "__main__":
    chat_cli()
