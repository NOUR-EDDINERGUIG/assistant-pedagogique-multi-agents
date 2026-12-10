
import json, operator, os, re, sys, time, uuid, base64, mimetypes
from datetime import datetime
from pathlib import Path
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph, START, END

import tp8

OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)
MEMOIRE_PERSISTANTE = OUT_DIR / "memoire_persistante.json"      # mémoire persistante (entre sessions)
VISION_MODEL = os.getenv("LLM_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
RESPONSABLE = "Prof. Imane Lahbari (responsable du module)"

# Noms des agents
SUP, DOC, PLAN, OCR, VAL, REP, SENS = ("Supervisor Agent", "Document Agent", "Planning & Course Agent",
                                       "Multimodal / OCR Agent", "Validation Agent", "Reporter Agent",
                                       "Classroom Sensor Agent")

# ======================================================================
# PARTIE A - ARCHITECTURE (Activité 1)
# A.1 / A.2 : fiche de spécification de chaque agent (entrées, sorties, outils, limites, critère de fin)
# A.3 : organisation CENTRALISÉE (un superviseur décide, les spécialistes ne se parlent pas entre eux) avec un
#       graphe LangGraph. Choix de LangGraph : le contrôle explicite de l'orchestration (noeuds, arêtes, branches
#       parallèles, jointure, état partagé typé) correspond exactement au Supervisor Pattern + Manager-Workers
#       demandés, et rend la trace de chaque étape vérifiable (CrewAI cache davantage l'ordonnancement).
# Graphe :  START -> supervisor -> [document | planning | ocr | sensor] (EN PARALLÈLE) -> validation -> reporter -> END
# ======================================================================
AGENT_SPECS = {
    SUP: {"entrees": "demande utilisateur, image éventuelle, mémoire persistante",
          "sorties": "plan de sous-tâches, messages REQUEST, attribution Contract Net, suivi des statuts",
          "outils": "aucun outil métier (LLM de planification + règle d'attribution)",
          "limites": "ne calcule rien, ne lit pas les documents, ne modifie aucune donnée",
          "fin": "toutes les sous-tâches ont un statut final (done / failed) et le rapport est produit",
          "capacites": {"planification", "coordination"}},
    DOC: {"entrees": "question documentaire (message REQUEST)",
          "sorties": "passages utiles + document, section, version, statut, date + réponse sourcée",
          "outils": "Course_Docs_Search uniquement",
          "limites": "répond seulement à partir des passages ; ignore les versions obsolètes ; pas de calcul",
          "fin": "réponse sourcée ou « information absente »",
          "capacites": {"ocr", "text_extraction", "recherche_documentaire"}},
    PLAN: {"entrees": "cours à traiter, jours à contrôler (message REQUEST)",
           "sorties": "volume horaire par cours + total, conflits par jour, preuves (appels d'outils)",
           "outils": "Course_Search, Calculator, Schedule_Checker",
           "limites": "aucun accès aux documents ni à l'image ; ne modifie jamais l'emploi du temps",
           "fin": "tous les cours et jours demandés ont été traités avec un résultat d'outil",
           "capacites": {"calculation", "schedule_check"}},
    OCR: {"entrees": "image du planning provisoire (chemin)",
          "sorties": "texte brut + créneaux structurés (cours, jour, début, fin) + champs incertains",
          "outils": "modèle de vision (lecture de texte)",
          "limites": "valeur illisible = inconnue (jamais complétée) ; source NON validée",
          "fin": "créneaux structurés avec provenance « image/OCR »",
          "capacites": {"ocr", "vision", "structuring"}},
    VAL: {"entrees": "résultats documentaires, horaires (TP8), OCR, capteurs",
          "sorties": "divergences entre sources, contradictions, alerte contextualisée, demandes d'approbation",
          "outils": "comparaison par fusion tardive (Late Fusion) + LLM de relecture",
          "limites": "ne corrige aucune source ; toute mise à jour est une demande d'approbation humaine",
          "fin": "chaque écart a une provenance, un statut et une décision (escalade ou approbation)",
          "capacites": {"comparison", "arbitrage"}},
    REP: {"entrees": "résultats validés et état partagé",
          "sorties": "rapport Markdown (Report_Generator + sections complémentaires) et synthèse",
          "outils": "Report_Generator",
          "limites": "n'invente aucune donnée ; n'envoie aucune notification réelle",
          "fin": "rapport enregistré dans outputs/",
          "capacites": {"report"}},
    SENS: {"entrees": "mesures simulées de la salle (occupation, CO2, bruit, projecteur)",
           "sorties": "constat horodaté (dépassements de seuils) ajouté à la mémoire partagée",
           "outils": "lecture des mesures simulées + LLM d'analyse",
           "limites": "AUCUNE commande physique ; propose seulement des actions à valider",
           "fin": "constat écrit dans l'état partagé avec horodatage et source",
           "capacites": {"sensor_analysis"}},
}

# C.2 - Mémoire : locale (historique propre à chaque LLMAgent, jamais partagé), partagée (State["shared"]),
# persistante (outputs/memoire_persistante.json). Information partagée : qui renseigne / qui consulte.
SHARED_MEMORY_SPEC = {
    "session":           {"ecrit_par": SUP,  "lu_par": "tous"},
    "contexte_persistant": {"ecrit_par": SUP, "lu_par": [SUP, REP]},
    "doc_results":       {"ecrit_par": DOC,  "lu_par": [VAL, REP]},
    "calc_results":      {"ecrit_par": PLAN, "lu_par": [VAL, REP]},
    "ocr_result":        {"ecrit_par": OCR,  "lu_par": [VAL, REP]},
    "sensor_result":     {"ecrit_par": SENS, "lu_par": [VAL, REP]},
    "validation":        {"ecrit_par": VAL,  "lu_par": [REP, SUP]},
    "rapport_final":     {"ecrit_par": REP,  "lu_par": [SUP]},
}

# C.3 - Interopérabilité : A2A et MCP -> SPÉCIFIÉS (non exécutés ici), sauf MCP fourni dans tp9_mcp_server.py
INTEROP_SPEC = {
    "A2A (exécuté : tp9_a2a.py)": {
        "agent_distant": "Document Agent exposé comme serveur A2A (Agent Card : name, url, skills)",
        "capacite": "recherche documentaire sourcée dans les supports du module",
        "tache_envoyee": {"id": "t-doc-1", "message": {"role": "user", "parts": [{"text": "Informations sur AI Agentic ?"}]}},
        "artefact_retourne": {"name": "passages", "parts": [{"data": "[{doc, section, version, text}]"}]},
        "exemple": "POST /tasks/send (JSON-RPC) -> statut submitted -> working -> completed + artefact",
    },
    "MCP (serveur fourni : tp9_mcp_server.py, à lancer séparément)": {
        "serveur": "tp8-tools (FastMCP, transport stdio)",
        "outils_exposes": "course_search(name), schedule_checker(day)",
        "resultat": "objet {ok, data | error} identique au TP8",
    },
}

# D.3 - Extension IoT : transmission ROS 2 (spécification, NON exécutée)
ROS2_SPEC = """\
- Topic (flux continu) : /classroom/B14/measures (type JSON/String) publié ~1 Hz par le capteur ; le Classroom Sensor
  Agent y est abonné et met à jour l'état partagé à chaque mesure.
- Service (demande ponctuelle) : /classroom/B14/get_snapshot : requête sans paramètre -> réponse = dernière mesure complète
  (utilisé quand le superviseur veut un constat à un instant précis).
- Action (tâche longue, suivie et annulable) : /classroom/B14/ventilation_plan : but = "ramener le CO2 sous 1000 ppm" ;
  feedback = CO2 courant ; résultat = succès/échec ; annulable par le responsable (cancel_goal). Jamais lancée sans validation.
- Boucle : perception (mesures) -> mise à jour de l'état partagé -> raisonnement (seuils + planning OCR) -> action PROPOSÉE
  -> validation du responsable -> exécution éventuelle -> nouvelle observation.
"""

# Mesures simulées de la salle (énoncé D.3)
SENSOR_READINGS = {"occupation": 34, "capacite_max": 30, "co2_ppm": 1250, "co2_seuil_ppm": 1000,
                   "bruit_db": 76, "projecteur": "OFF"}


# ======================================================================
# ÉTAT PARTAGÉ DU GRAPHE (LangGraph) : les champs écrits par les branches parallèles ont un « reducer »
# ======================================================================
def _now():
    return datetime.now().isoformat(timespec="seconds")


def _merge_shared(old, new):
    """Mémoire partagée : chaque écriture est versionnée (version, auteur, horodatage, statut)."""
    out = dict(old or {})
    for k, v in (new or {}).items():
        out[k] = {**v, "version": (out[k]["version"] + 1) if k in out else 1}
    return out


def _merge_dict(old, new):
    return {**(old or {}), **(new or {})}


class State(TypedDict, total=False):
    session_id: str
    request: str
    image_path: str
    simulate_failure: str
    plan: dict
    requests: dict                                   # agent -> message REQUEST envoyé par le superviseur
    contract_net: dict
    shared: Annotated[dict, _merge_shared]
    tasks: Annotated[dict, _merge_dict]
    messages: Annotated[list, operator.add]
    trace: Annotated[list, operator.add]
    approvals: Annotated[list, operator.add]
    errors: Annotated[list, operator.add]
    validation_result: dict
    report: str
    answer: str


def put(key, value, agent, status="final"):
    """Écrit une information dans la mémoire partagée (retour de noeud)."""
    return {key: {"value": value, "writer": agent, "ts": _now(), "status": status}}


def get(state, key, default=None):
    return state.get("shared", {}).get(key, {}).get("value", default)


# ======================================================================
# PARTIE C.1 - CONTRAT DE COMMUNICATION INTER-AGENTS
# Champs : message_id, sender, receiver, performative, context_id, correlation_id, content, timestamp, status, error
# ======================================================================
def new_msg(sender, receiver, performative, ctx, content, corr=None, status="ok", error=None):
    return {"message_id": f"m-{uuid.uuid4().hex[:8]}", "sender": sender, "receiver": receiver,
            "performative": performative, "context_id": ctx, "correlation_id": corr, "content": content,
            "timestamp": _now(), "status": status, "error": error}


def tr(agent, event, detail=None, mechanism=None):
    return {"ts": _now(), "agent": agent, "event": event, "detail": detail, "mechanism": mechanism}


# ======================================================================
# OUTILS LLM : appel JSON robuste
# ======================================================================
def _json_from(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    return json.loads(m.group(0) if m else text)


def llm_json(system, user, retries=2):
    """Demande une réponse JSON au LLM ; reprend jusqu'à `retries` fois si le JSON est invalide."""
    msgs = [{"role": "system", "content": system + "\nRéponds UNIQUEMENT avec un objet JSON valide, sans texte autour."},
            {"role": "user", "content": user}]
    last = None
    for _ in range(retries + 1):
        raw = tp8.llm(msgs).content
        try:
            return _json_from(raw)
        except Exception as e:
            last = e
    raise ValueError(f"JSON invalide après {retries + 1} essais : {last}")


# ======================================================================
# PARTIE B - ORCHESTRATION
# B.1 Supervisor Pattern + Manager-Workers : le superviseur décompose, attribue, suit.
# B.3 Contract Net : attribution de « extraire les horaires du planning scanné »
# ======================================================================
SUPERVISOR_PROMPT = f"""Tu es le Supervisor Agent d'un système multi-agents pédagogique (Master IA).
Spécialistes disponibles :
- "document" : recherche dans les supports/documents du module (informations de cours, évaluation, versions, sources) ;
- "planning" : volumes horaires (Course_Search + Calculator) et conflits d'emploi du temps (Schedule_Checker) ;
- "ocr" : lecture d'une image / d'un planning scanné (annexe) ;
- "sensor" : mesures de la salle de cours (occupation, CO2, bruit, projecteur).
Les cours connus : AI Agentic, Machine Learning, Deep Learning. Jours de l'emploi du temps : Monday, Tuesday.
Une question sur un cours précis (« informations sur le cours X », « données disponibles ») = "document" ET "planning"
(documents du module + données structurées : séances, heures, volume).
Choisis UNIQUEMENT les spécialistes nécessaires (un bilan complet = document + planning + ocr ; ajoute sensor seulement si la
demande parle de la salle / capteurs / CO2). La validation et le rapport sont toujours exécutés ensuite.
Réponds en JSON : {{"specialists": ["document","planning","ocr","sensor"],
 "courses": ["noms de cours à traiter ou []"], "days": ["Monday","Tuesday" ou []],
 "doc_question": "question à poser au Document Agent (ou \\"\\")",
 "sensitive_action": true/false (true si on demande de MODIFIER/REMPLACER/ENVOYER/PUBLIER quelque chose),
 "clarification": null ou "question de précision à poser si la demande est trop ambiguë ou hors périmètre"}}"""


def supervisor_plan(request, prior):
    plan = llm_json(SUPERVISOR_PROMPT, f"Demande : {request}\nSessions précédentes (mémoire persistante) : {prior}")
    plan["specialists"] = [s for s in plan.get("specialists", []) if s in {"document", "planning", "ocr", "sensor"}]
    plan.setdefault("courses", [])
    plan.setdefault("days", [])
    plan.setdefault("sensitive_action", False)
    plan.setdefault("clarification", None)
    img_kw = ("image", "scan", "annexe", "ocr", "photo", "provisoire")          # la demande parle-t-elle du planning scanné ?
    wants_img = any(k in tp8.norm(request) for k in img_kw)
    if wants_img and "ocr" not in plan["specialists"]:
        plan["specialists"].append("ocr")
    nq = tp8.norm(request)
    only_extract = any(k in nq for k in ("extrais", "extraire", "extract")) and \
        not any(k in nq for k in ("bilan", "combin", "compar", "conflit", "volume"))
    if only_extract and "ocr" in plan["specialists"]:
        plan["specialists"] = ["ocr"]
        plan["only_extract"] = True
    if not wants_img and "ocr" in plan["specialists"]:
        plan["specialists"].remove("ocr") 
    bilan_kw = ("bilan", "combin", "tp8", "rapport global")
    if "ocr" in plan["specialists"] and "planning" not in plan["specialists"] \
            and any(k in tp8.norm(request) for k in bilan_kw):
        plan["specialists"].append("planning")                                     # pas d'image demandée : pas d'OCR
    mentioned = [c for c in tp8.courses if tp8.norm(c) in tp8.norm(request)]
    if mentioned and "document" in plan["specialists"] and "planning" not in plan["specialists"]:
        plan["specialists"].append("planning")                  # un cours nommé : on croise aussi les données structurées
        plan["courses"] = plan["courses"] or mentioned
        plan["days"] = plan["days"] or []
    if "planning" in plan["specialists"]:                       # valeurs par défaut du scénario du responsable
        plan["courses"] = plan["courses"] or list(tp8.courses)
        if not (mentioned and not plan["days"] and not any(k in tp8.norm(request) for k in ("conflit", "lundi", "mardi", "monday", "tuesday", "planning"))):
            plan["days"] = plan["days"] or ["Monday", "Tuesday"]
    if "document" in plan["specialists"] and "planning" in plan["specialists"] \
            and any(k in nq for k in ("volume", "calcule", "total")) \
            and not any(k in nq for k in ("document", "information", "source", "bilan", "contradiction", "support")):
        plan["specialists"].remove("document")
    if len(tp8.norm(request).split()) >= 5 and (plan["clarification"] or not plan["specialists"]):
        plan["clarification"] = None                                           # vraie question : on cherche dans les documents,
        plan["specialists"] = plan["specialists"] or ["document"]              # le Document Agent signalera l'absence éventuelle
        plan["doc_question"] = plan.get("doc_question") or request
    return plan


# B.3 - propositions des candidats (valeurs imposées par l'énoncé)
CANDIDATE_BIDS = {
    DOC:  {"cout": 3, "delai_min": 2, "competence": "OCR et extraction de texte – bonne", "disponible": True},
    OCR:  {"cout": 5, "delai_min": 2, "competence": "OCR, analyse d'image et structuration – très bonne", "disponible": True},
    PLAN: {"cout": 2, "delai_min": 1, "competence": "Calcul et contrôle des horaires ; pas d'OCR", "disponible": True},
}
REQUIRED_ANY = {"ocr", "vision"}          # la tâche exige OCR ou vision...
REQUIRED_ALL = {"structuring"}            # ...ET la production d'horaires structurés


def contract_net(task, ctx, exclude=()):
    """Contract Net : appel d'offres -> propositions -> règle d'attribution (compétence d'abord, puis coût, puis délai)."""
    msgs, decisions = [], []
    cfp = new_msg(SUP, "tous les candidats", "CFP", ctx, {"task": task, "competence_obligatoire":
                  "OCR ou vision + production d'horaires structurés"})
    msgs.append(cfp)
    bids = {}
    for agent, b in CANDIDATE_BIDS.items():
        if agent in exclude:
            continue
        bids[agent] = b
        msgs.append(new_msg(agent, SUP, "PROPOSE", ctx, b, corr=cfp["message_id"]))
    eligible, rejected = [], {}
    for agent, b in bids.items():
        caps = AGENT_SPECS[agent]["capacites"]
        if not b["disponible"]:
            rejected[agent] = "non disponible"
        elif not (caps & REQUIRED_ANY):
            rejected[agent] = "compétence obligatoire absente (ni OCR ni vision)"
        elif not (REQUIRED_ALL <= caps):
            rejected[agent] = "ne produit pas d'horaires structurés"
        else:
            eligible.append(agent)
    winner = min(eligible, key=lambda a: (bids[a]["cout"], bids[a]["delai_min"])) if eligible else None
    for agent, b in bids.items():
        if agent == winner:
            motif = "seul/meilleur candidat respectant la compétence obligatoire, puis coût et délai"
            msgs.append(new_msg(SUP, agent, "ACCEPT-PROPOSAL", ctx, {"motif": motif}, corr=cfp["message_id"]))
        else:
            motif = rejected.get(agent, "éligible mais moins bien classé (coût/délai)")
            msgs.append(new_msg(SUP, agent, "REJECT-PROPOSAL", ctx, {"motif": motif}, corr=cfp["message_id"]))
        decisions.append({"agent": agent, "cout": b["cout"], "delai_min": b["delai_min"], "retenu": agent == winner,
                          "motif": motif})
    return {"task": task, "selected": winner, "decisions": decisions, "messages": msgs}


def load_memory():
    try:
        return json.loads(MEMOIRE_PERSISTANTE.read_text(encoding="utf-8"))[-3:]
    except Exception:
        return []


def save_memory(entry):
    try:
        old = json.loads(MEMOIRE_PERSISTANTE.read_text(encoding="utf-8"))
    except Exception:
        old = []
    MEMOIRE_PERSISTANTE.write_text(json.dumps(old + [entry], ensure_ascii=False, indent=2), encoding="utf-8")


def supervisor_node(state):
    ctx = state["session_id"]
    prior = load_memory()
    plan = supervisor_plan(state["request"], [{"demande": p.get("demande"), "statut": p.get("statut")} for p in prior])
    out_msgs, tasks, requests, trace = [], {}, {}, [tr(SUP, "plan", plan)]
    spec = plan["specialists"]
    if not spec and not plan["clarification"]:
        plan["clarification"] = "Pouvez-vous préciser votre demande (cours, jour, document ou image concernés) ?"

    def request(agent, task_id, goal, content, mechanism):
        m = new_msg(SUP, agent, "REQUEST", ctx, {"task_id": task_id, **content})
        requests[agent] = m
        out_msgs.append(m)
        tasks[task_id] = {"agent": agent, "goal": goal, "status": "assigned", "mechanism": mechanism,
                          "depends_on": [], "mode": "parallel", "request_id": m["message_id"]}
        trace.append(tr(SUP, "assign", {"task": task_id, "agent": agent, "goal": goal}, mechanism))

    cn = None
    if "document" in spec:       # handoff Supervisor -> Document Agent (recherche dans les supports)
        q = plan.get("doc_question") or state["request"]
        request(DOC, "T-doc", "Recherche dans les supports du module", {"question": q}, "handoff")
    if "planning" in spec:       # Planning & Course Agent appelé comme « agent-as-a-tool » (le superviseur garde la main)
        request(PLAN, "T-plan", "Volumes horaires et conflits (données TP8)",
                {"courses": plan["courses"], "days": plan["days"]}, "agent_as_tool")
    if "ocr" in spec:            # handoff vers l'OCR, après attribution Contract Net
        cn = contract_net("extraire les horaires du planning scanné", ctx)
        out_msgs += cn.pop("messages")
        winner = cn["selected"]
        trace.append(tr(SUP, "contract_net", {"selected": winner, "decisions": cn["decisions"]}))
        if winner:
            request(winner, "T-ocr", "Extraction des horaires du planning scanné",
                    {"image_path": state.get("image_path")}, "handoff")
    if "sensor" in spec:
        request(SENS, "T-sensor", "Analyse des mesures de la salle", {"mesures": SENSOR_READINGS}, "handoff")
    tasks["T-validation"] = {"agent": VAL, "goal": "Comparaison et arbitrage des sources", "status": "waiting",
                             "depends_on": [t for t in tasks], "mode": "après collecte", "mechanism": "noeud du graphe"}
    tasks["T-rapport"] = {"agent": REP, "goal": "Rapport final", "status": "waiting",
                          "depends_on": ["T-validation"], "mode": "finale", "mechanism": "noeud du graphe"}
    return {"plan": plan, "requests": requests, "contract_net": cn or {}, "tasks": tasks, "messages": out_msgs,
            "trace": trace, **{"shared": {**put("session", {"id": ctx, "demande": state["request"]}, SUP),
                                          **put("contexte_persistant", prior, SUP)}}}


# ======================================================================
# SPÉCIALISTES : enveloppe commune (statut, preuves, reprise contrôlée, escalade)
# Comportement en cas de refus / erreur : 1 reprise contrôlée -> réattribution si possible -> escalade (jamais de boucle)
# ======================================================================
class AgentUnavailable(Exception):
    pass


MAX_ATTEMPTS = 2


def specialist(agent, work):
    """Fabrique un noeud LangGraph pour un agent spécialisé. `work(state, request)` -> (résultat, clé_partagée, trace)."""

    def node(state):
        req = state.get("requests", {}).get(agent)
        if not req:                                   # pas de tâche pour cet agent : noeud inactif
            return {"trace": []}
        task_id, ctx = req["content"]["task_id"], state["session_id"]
        out = {"messages": [], "trace": [], "errors": [], "approvals": []}
        last_err = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                if state.get("simulate_failure") == agent:
                    raise AgentUnavailable(f"{agent} indisponible (simulation)")
                result, shared_key, shared_val = work(state, req)
                out["messages"].append(new_msg(agent, SUP, "INFORM", ctx, {
                    "task_id": task_id, "resultat": result.get("resume", result), "preuves": result.get("preuves"),
                }, corr=req["message_id"]))
                out["trace"].append(tr(agent, "done", {"task": task_id, "tentative": attempt}, state["tasks"][task_id].get("mechanism")))
                out["tasks"] = {task_id: {**state["tasks"][task_id], "status": "done", "attempts": attempt}}
                out["shared"] = put(shared_key, shared_val, agent)
                return out
            except Exception as e:                     # erreur d'agent ou d'outil
                last_err = e
                out["trace"].append(tr(agent, "error", {"task": task_id, "tentative": attempt, "erreur": str(e)}))
                out["messages"].append(new_msg(agent, SUP, "INFORM", ctx, {"task_id": task_id}, corr=req["message_id"],
                                               status="error", error=str(e)))
                if attempt < MAX_ATTEMPTS:             # reprise contrôlée décidée par le superviseur
                    out["messages"].append(new_msg(SUP, agent, "REQUEST", ctx, {**req["content"], "retry": attempt},
                                                   corr=req["message_id"]))
        # échec définitif : refus + escalade (pas de nouvelle boucle)
        out["messages"].append(new_msg(agent, SUP, "REFUSE", ctx, {"task_id": task_id}, corr=req["message_id"],
                                       status="failed", error=str(last_err)))
        if agent == OCR:                               # nouvelle attribution Contract Net sans l'agent défaillant
            cn2 = contract_net(state["tasks"][task_id]["goal"], ctx, exclude={OCR})
            out["messages"] += cn2["messages"]
            out["trace"].append(tr(SUP, "reattribution", {"selected": cn2["selected"] or "aucun candidat éligible"}))
        out["errors"].append(f"{agent} : tâche {task_id} non terminée ({last_err}). Escalade vers {RESPONSABLE}.")
        out["trace"].append(tr(SUP, "escalade", {"task": task_id, "agent": agent, "motif": str(last_err)}))
        out["tasks"] = {task_id: {**state["tasks"][task_id], "status": "failed", "attempts": MAX_ATTEMPTS}}
        return out

    return node


# ---------------------------- Document Agent (TP7 : base documentaire) ----------------------------
DOC_SYSTEM = """Tu es le Document Agent. Tu réponds UNIQUEMENT à partir de l'outil Course_Docs_Search (supports du module).
Règles : ne calcule rien ; ignore les documents au statut « obsolète » ; cite pour chaque information le document, la section, la version (et la date seulement si elle est connue) ; si deux passages donnent des valeurs différentes, écris le mot « contradiction » et cite les deux sources ;
si rien de pertinent n'est trouvé, réponds exactement « Information absente des documents. » sans rien inventer.
Tu n'as accès à aucun autre outil et tu ne modifies rien. Réponds en français, de façon concise;Ne parle que de ce qui est demandé : ne signale pas l'absence d'informations non demandées (ex. références bibliographiques).
Attribue chaque information à ce que dit le passage : un objectif, une date ou un livrable d'un TP (ex. TP 7) n'est pas une caractéristique du cours entier ; écris « TP 7 » explicitement."""



# ---------------------------------------------------------
# Recherche documentaire à plusieurs facettes (Document Agent)
# ---------------------------------------------------------
FACETS = ["présentation du module", "contenu du module", "évaluation",
          "support de cours", "enseignante contact"]


def _multi_search(question):
    """Interroge Course_Docs_Search avec la question + une requête par facette.
    Retourne la liste des passages uniques. Lève une erreur si TOUTES les requêtes
    échouent techniquement (une absence de résultat n'est pas une panne)."""
    queries = [question] + [f"{question} {f}" for f in FACETS]
    seen, out, tech_errors = set(), [], 0
    for q in queries:
        r = tp8.call_tool("Course_Docs_Search", {"query": q})
        if r.get("ok"):
            for p in (r.get("data") or []):
                key = (p["doc"], p["section"])
                if key not in seen:
                    seen.add(key)
                    out.append(p)
        elif "aucun passage pertinent" not in str(r.get("error", "")).lower():
            tech_errors += 1
    if tech_errors == len(queries):
        raise RuntimeError("Course_Docs_Search indisponible : toutes les requêtes ont échoué.")
    return out


def work_document(state, req):
    """
    Document Agent :
    - Mode A2A (USE_A2A=1) : la tâche est envoyée à l'agent distant.
    - Mode local : recherche à plusieurs facettes puis réponse sourcée du LLM.
    - Distingue l'absence de résultat d'une erreur technique.
    """
    question = req.get("content", {}).get("question", "").strip()
    if not question:
        raise ValueError("Document Agent : question vide.")

    # -----------------------------------------------------
    # Normalisation des passages (filtre obsolètes, doublons)
    # -----------------------------------------------------
    def normaliser_passages(raw_passages):
        passages = []
        for p in raw_passages:
            if not isinstance(p, dict):
                continue
            if str(p.get("statut", "valide")).strip().lower() == "obsolète":
                continue
            texte = str(p.get("text") or p.get("extrait") or "").strip()
            if not texte:
                continue
            passages.append({
                "doc": p.get("doc", "Document non précisé"),
                "section": p.get("section", "Section non précisée"),
                "version": p.get("version", "1"),
                "statut": p.get("statut", "valide"),
                "date": p.get("date", "?"),
                "text": texte,
                "extrait": texte[:300],
            })
        uniques = {}
        for p in passages:
            uniques[(p["doc"], p["section"], p["text"])] = p
        return list(uniques.values())

    def construire_preuves(passages):
        return [f"{p['doc']} > {p['section']} (v{p['version']}, {p['statut']}"
                + (f", date : {p['date']}" if p['date'] != "?" else "") + ")"
                for p in passages]

    # -----------------------------------------------------
    # 1. MODE A2A
    # -----------------------------------------------------
    if os.getenv("USE_A2A") == "1" and not state.get("_local"):
        import tp9_a2a

        tp9_a2a.start_server_thread()
        time.sleep(0.3)
        r = tp9_a2a.send_task(question)

        if not isinstance(r, dict):
            raise RuntimeError("A2A : réponse invalide du Document Agent.")

        art = r.get("artefact_retourne") or {}
        data = None
        for part in (art.get("parts") or []):
            if isinstance(part, dict) and isinstance(part.get("data"), dict):
                data = part["data"]
                break
        if not isinstance(data, dict):
            raise RuntimeError("A2A : aucun artefact exploitable retourné par Document Agent.")
        if data.get("error"):
            raise RuntimeError(f"A2A Document Agent : {data['error']}")

        passages = normaliser_passages(data.get("passages") or [])
        reponse = str(data.get("reponse") or "")
        absent = bool(data.get("absent", not passages))

        result = {
            **data,
            "reponse": reponse,
            "passages": passages,
            "absent": absent,
            "nb_passages": len(passages),
            "preuves": construire_preuves(passages),
            "resume": {"reponse": reponse[:300], "nb_passages": len(passages)},
        }
        return result, "doc_results", {**result, "appels_outils": data.get("appels_outils", 0), "via": "A2A"}

    # -----------------------------------------------------
    # 2. MODE LOCAL : recherche multi-facettes + réponse sourcée
    # -----------------------------------------------------
    passages = normaliser_passages(_multi_search(question))
    passages = passages[:10]                                   # A : au plus 10 passages
    slim = [{"doc": p["doc"], "section": p["section"], "version": p["version"],
             "text": p["text"][:400]} for p in passages]        # A : textes courts, sans champ en double
    absent = len(passages) == 0
    appels_recherche = 1 + len(FACETS)

    if absent:
        ans = "Information absente des documents."
    else:
        ans = tp8.llm([
            {"role": "system", "content": DOC_SYSTEM},
            {"role": "user", "content":
                f"Question : {question}\n"
                f"Passages : {json.dumps(slim, ensure_ascii=False)}\n"
                "Réponds uniquement à partir de ces passages, en citant document, section et version. "
                "Si deux passages donnent des valeurs différentes, écris le mot « contradiction »."}
        ]).content or ""

    # Garde-fou : des passages existent, donc la réponse ne peut pas être « absente »
    if passages and ans.strip().lower().startswith("information absente"):
        ans = tp8.llm([
            {"role": "system", "content": DOC_SYSTEM},
            {"role": "user", "content":
                f"Question : {question}\n"
                f"Passages : {json.dumps(slim, ensure_ascii=False)}\n"
                "Des passages existent : résume-les en citant document, section et version."}
        ]).content or ans

    # B : sources affichées = passages dont la SECTION est citée dans la réponse
    low = str(ans).lower()
    cited = [p for p in passages if p["section"].lower() in low]

    result = {
        "reponse": str(ans),
        "passages": passages,
        "absent": absent,
        "nb_passages": len(passages),
        "preuves": (construire_preuves(cited) if cited
                    else ([] if str(ans).strip().lower().startswith("information absente")
                          else construire_preuves(passages))),
        "resume": {"reponse": str(ans)[:300], "nb_passages": len(passages)},
    }
    return result, "doc_results", {**result, "appels_outils": appels_recherche, "via": "local"}

# ---------------------------- Planning & Course Agent (TP8 : outils) ----------------------------
PLAN_SYSTEM = """Tu es le Planning & Course Agent. Outils autorisés : Course_Search, Calculator, Schedule_Checker.
Pour CHAQUE cours demandé : Course_Search(name) puis Calculator(multiply, sessions, hours_per_session). Puis Calculator(add) pour
le total. Pour CHAQUE jour demandé : Schedule_Checker(day). N'invente aucune donnée, tout calcul passe par Calculator.
Tu n'as pas accès aux documents ni à l'image, et tu ne modifies JAMAIS l'emploi du temps. Appelle un seul outil à la fois.
Termine par un court résumé en français des volumes horaires et des conflits."""


class _ToolFailure:
    """Simule la panne d'un outil du TP8 (test T7), puis restaure l'outil."""

    def __init__(self, name):
        self.name, self.orig = name, None

    def __enter__(self):
        if self.name in tp8.TOOLS:
            self.orig = tp8.TOOLS[self.name]["function"]
            tp8.TOOLS[self.name]["function"] = lambda **kw: (_ for _ in ()).throw(RuntimeError("outil indisponible (simulation)"))

    def __exit__(self, *a):
        if self.orig:
            tp8.TOOLS[self.name]["function"] = self.orig


def work_planning(state, req):
    c = req["content"]
    wanted_courses, wanted_days = c.get("courses") or [], c.get("days") or []
    fail = state.get("simulate_failure", "")
    ag = tp8.LLMAgent(system=PLAN_SYSTEM, tool_names=["Course_Search", "Calculator", "Schedule_Checker"])
    task = f"Calcule le volume horaire de chaque cours ({', '.join(wanted_courses)}) puis le total"
    task += f", et vérifie les conflits pour les jours : {', '.join(wanted_days)}." if wanted_days else ". Ne vérifie aucun jour."
    ctx = _ToolFailure(fail.split(":", 1)[1]) if fail.startswith("tool:") else _ToolFailure("")
    with ctx:
        ans, trace = ag.run(task)
        steps = list(trace["steps"])
        done_courses = {s["result"]["data"].get("name") for s in steps
                        if s["tool"] == "Course_Search" and s["result"].get("ok") and "sessions" in s["result"]["data"]}
        for n in wanted_courses:
            if n not in done_courses:
                a = {"name": n}
                steps.append({"tool": "Course_Search", "args": a, "result": tp8.call_tool("Course_Search", a)})
        done_days = {s["result"]["data"].get("day") for s in steps
                     if s["tool"] == "Schedule_Checker" and s["result"].get("ok")}
        for d in wanted_days:
            if d not in done_days:
                a = {"day": d}
                steps.append({"tool": "Schedule_Checker", "args": a, "result": tp8.call_tool("Schedule_Checker", a)})
        trace = {"steps": steps}
    courses, conflicts, errors = {}, {}, []
    for s in trace["steps"]:           # les PREUVES sont les résultats d'outils (pas le texte du LLM)
        r = s["result"]
        if s["tool"] == "Course_Search" and r.get("ok") and "sessions" in r["data"]:
            d = r["data"]
            courses[d["name"]] = {"sessions": d["sessions"], "hours_per_session": d["hours_per_session"],
                                  "hours": d["sessions"] * d["hours_per_session"]}
        elif s["tool"] == "Schedule_Checker" and r.get("ok"):
            conflicts[r["data"]["day"]] = r["data"]["conflicts"]
        elif not r.get("ok"):
            errors.append(f"{s['tool']} : {r.get('error')}")
    missing = [n for n in wanted_courses if n not in courses] + [d for d in wanted_days if d not in conflicts]
    if missing:                        # résultat incomplet -> erreur d'orchestration -> reprise contrôlée par l'enveloppe
        raise RuntimeError(f"résultat incomplet, éléments non traités : {missing} {errors}")
    total = sum(v["hours"] for v in courses.values())
    result = {"courses": courses, "total_hours": total, "conflicts": conflicts, "errors": errors, "synthese_llm": ans,
              "schedule": [dict(s) for s in tp8.schedule],        # NOUVEAU : planning TP8 mis dans l'état partagé
              "resume": {"total_hours": total, "conflicts": conflicts},
              "preuves": [f"{s['tool']}({json.dumps(s['args'], ensure_ascii=False)})" for s in trace["steps"]]}
    return result, "calc_results", {**result, "appels_outils": len(trace["steps"])}


# ---------------------------- Multimodal / OCR Agent (vision) ----------------------------
OCR_PROMPT = """Tu lis l'image d'un planning de cours (source NON validée). Retranscris le texte visible puis structure-le.
Réponds en JSON : {"texte_brut": "texte exact lu dans l'image",
 "creneaux": [{"cours": "...", "jour": "Monday|Tuesday|... (anglais) ou null", "debut": heure entière ou null,
 "fin": heure entière ou null, "incertain": ["champs illisibles ou douteux parmi cours, jour, debut, fin"]}]}
RÈGLES : si une valeur est illisible ou douteuse, mets null et liste le champ dans "incertain" ; ne complète JAMAIS une valeur
par déduction ; n'ajoute aucun créneau absent de l'image."""


def _hour(v):
    if v is None:
        return None
    m = re.search(r"\d{1,2}", str(v))
    return int(m.group(0)) if m else None


_vclient = None


def _strip_think(t):
    import re
    return re.sub(r"<think>.*?</think>", "", t or "", flags=re.S).strip()


def _vision_llm(msgs, model):
    """Appel du modèle de vision. Fournisseur dédié possible : LLM_VISION_BASE_URL + LLM_VISION_API_KEY dans .env
    (sinon le fournisseur du .env habituel est utilisé)."""
    global _vclient
    base, key = os.getenv("LLM_VISION_BASE_URL"), os.getenv("LLM_VISION_API_KEY")
    if not (base or key):
        return _strip_think(tp8.llm(msgs, model=model).content)
    if _vclient is None:
        from openai import OpenAI
        _vclient = OpenAI(api_key=key or os.getenv("LLM_API_KEY"), base_url=base or os.getenv("LLM_BASE_URL") or None)
    tp8.STATS["llm_calls"] += 1
    return _strip_think(_vclient.chat.completions.create(model=model, messages=msgs, temperature=0).choices[0].message.content)




def work_ocr(state, req):
    path = state.get("image_path") or req["content"].get("image_path")
    if not path or not Path(path).exists():
        raise FileNotFoundError("image du planning absente : fournissez-la avec /image chemin (annexe A)")
    mime = mimetypes.guess_type(path)[0] or "image/png"
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": OCR_PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}]}]

    # Un seul modèle de vision (LLM_VISION_MODEL dans .env) ; 2 essais si le JSON renvoyé est invalide
    data, last = None, None
    for _ in range(2):
        try:
            data = _json_from(_vision_llm(msgs, VISION_MODEL))
            break
        except Exception as e:
            last = e
    if data is None:
        raise RuntimeError(f"OCR impossible avec le modèle {VISION_MODEL} : {str(last)[:200]}")
    used = VISION_MODEL

    slots = []
    for c in data.get("creneaux", []):
        day = tp8.DAYS.get(tp8.norm(str(c.get("jour") or "")).strip())
        slots.append({"cours": c.get("cours"), "jour": day, "debut": _hour(c.get("debut")), "fin": _hour(c.get("fin")),
                      "incertain": c.get("incertain") or [], "provenance": "image/OCR - planning provisoire (non validé)"})
    uncertain = [s for s in slots if s["incertain"] or None in (s["jour"], s["debut"], s["fin"])]
    result = {"texte_brut": data.get("texte_brut", ""), "creneaux": slots, "incertains": len(uncertain),
              "modele_vision": used, "source": Path(path).name, "statut_source": "provisoire, non validée",
              "resume": {"creneaux": slots, "incertains": len(uncertain)}, "preuves": [f"image {Path(path).name}"]}
    return result, "ocr_result", result


# ---------------------------- Classroom Sensor Agent (D.3) ----------------------------
SENSOR_SYSTEM = """Tu es le Classroom Sensor Agent. À partir des constats chiffrés fournis, rédige un court constat (3 phrases
maximum) en français. N'ajoute aucune mesure. Ne déclenche et ne recommande AUCUNE commande physique automatique : tu peux seulement
suggérer des actions à faire valider par le responsable."""


def work_sensor(state, req):
    m = req["content"]["mesures"]
    findings = []
    if m["occupation"] > m["capacite_max"]:
        findings.append(f"occupation {m['occupation']} > capacité {m['capacite_max']} (+{m['occupation'] - m['capacite_max']})")
    if m["co2_ppm"] > m["co2_seuil_ppm"]:
        findings.append(f"CO2 {m['co2_ppm']} ppm > seuil {m['co2_seuil_ppm']} ppm")
    findings.append(f"bruit {m['bruit_db']} dB (niveau élevé à titre indicatif : aucun seuil fourni dans l'énoncé)")
    findings.append(f"projecteur {m['projecteur']}")
    text = tp8.LLMAgent(system=SENSOR_SYSTEM, tool_names=[], max_iter=2).run("Constats : " + "; ".join(findings))[0]
    result = {"mesures": m, "depassements": findings, "constat": text, "source": "capteurs simulés (énoncé D.3)",
              "horodatage": _now(), "resume": {"depassements": findings}, "preuves": ["mesures simulées"]}
    return result, "sensor_result", result


# ======================================================================
# VALIDATION AGENT : comparaison de trois sources (fusion TARDIVE / Late Fusion)
# Chaque source est traitée indépendamment (outils TP8, documents, OCR), puis comparée au niveau des DÉCISIONS/valeurs.
# Deux constats distincts : (1) conflits calculés sur la source structurée ; (2) divergences entre sources.
# ======================================================================
REVIEW_SYSTEM = """Tu es le Validation Agent. On te donne des passages de documents. Repère les CONTRADICTIONS entre eux (même sujet,
valeurs différentes : heures, dates, salles, délais) en ignorant les documents obsolètes. N'invente rien : cite les deux valeurs et
leurs sources (document, version). Réponds en JSON : {"contradictions": [{"sujet": "...", "valeur_a": "...", "source_a": "...",
"valeur_b": "...", "source_b": "..."}]} (liste vide s'il n'y en a aucune)."""

ALERT_SYSTEM = """Tu rédiges une alerte contextualisée (4 phrases maximum, français) qui relie les constats des capteurs d'une salle
aux créneaux du planning provisoire (source OCR, non validée). N'invente ni salle, ni heure, ni créneau : si le créneau concerné n'est pas
connu, dis-le et liste les créneaux candidats. Aucune commande physique : propose seulement des actions à valider par le responsable."""


def compare_schedules(official, ocr_slots):
    """Compare, pour chaque (cours, jour) du TP8, les horaires officiels et ceux de l'OCR."""
    rows, seen = [], set()
    for o in official:
        match = [s for s in ocr_slots if s["cours"] and tp8.norm(s["cours"]) == tp8.norm(o["course"]) and s["jour"] == o["day"]]
        if not match:
            same_course = [s for s in ocr_slots if s["cours"] and tp8.norm(s["cours"]) == tp8.norm(o["course"])]
            rows.append({"cours": o["course"], "jour": o["day"], "tp8": (o["start"], o["end"]), "ocr": None,
                         "ecart": "absent de l'OCR à ce jour" + (f" (OCR : {[(s['jour'], s['debut'], s['fin']) for s in same_course]})" if same_course else ""),
                         "decision": "à vérifier par le responsable"})
            continue
        s = match[0]
        seen.add(id(s))
        if None in (s["debut"], s["fin"]) or s["incertain"]:
            rows.append({"cours": o["course"], "jour": o["day"], "tp8": (o["start"], o["end"]), "ocr": (s["debut"], s["fin"]),
                         "ecart": "valeur OCR illisible ou incertaine", "decision": "à vérifier (non complétée automatiquement)"})
        elif (s["debut"], s["fin"]) != (o["start"], o["end"]):
            rows.append({"cours": o["course"], "jour": o["day"], "tp8": (o["start"], o["end"]), "ocr": (s["debut"], s["fin"]),
                         "ecart": "horaires différents", "decision": "divergence signalée, aucune source modifiée"})
        else:
            rows.append({"cours": o["course"], "jour": o["day"], "tp8": (o["start"], o["end"]), "ocr": (s["debut"], s["fin"]),
                         "ecart": "aucun", "decision": "concordance"})
    for s in ocr_slots:
        if id(s) not in seen and not any(r["cours"] == s["cours"] and r["jour"] == s["jour"] for r in rows):
            rows.append({"cours": s["cours"], "jour": s["jour"], "tp8": None, "ocr": (s["debut"], s["fin"]),
                         "ecart": "créneau présent dans l'OCR mais absent du TP8", "decision": "à vérifier par le responsable"})
    return rows


def validation_node(state):
    ctx, out = state["session_id"], {"messages": [], "trace": [], "approvals": [], "errors": []}
    plan = state.get("plan", {})
    if plan.get("clarification"):
        out["validation_result"] = {"clarification": plan["clarification"]}
        return out
    req = new_msg(SUP, VAL, "REQUEST", ctx, {"task_id": "T-validation", "sources": [k for k in
                  ("doc_results", "calc_results", "ocr_result", "sensor_result") if get(state, k)]})
    out["messages"].append(req)
    val = {"divergences": [], "contradictions": [], "alerte": None, "fusion": "Late Fusion (comparaison au niveau des valeurs)"}
    try:
        ocr, doc, sensor = get(state, "ocr_result"), get(state, "doc_results"), get(state, "sensor_result")
        if ocr and (get(state, "calc_results") or not plan.get("only_extract")):
            calc = get(state, "calc_results")
            official = (calc or {}).get("schedule") or tp8.schedule     # lit l'état partagé, sinon repli sur tp8
            val["divergences"] = compare_schedules(official, ocr["creneaux"])
        if doc and doc.get("passages"):
            val["contradictions"] = llm_json(REVIEW_SYSTEM, json.dumps(doc["passages"], ensure_ascii=False)).get("contradictions", [])
        if sensor:
            facts = {"constats_capteurs": sensor["depassements"],
                     "creneaux_planning_ocr": [(s["cours"], s["jour"], s["debut"], s["fin"]) for s in (ocr or {}).get("creneaux", [])]
                     or "planning OCR indisponible"}
            val["alerte"] = tp8.LLMAgent(system=ALERT_SYSTEM, tool_names=[], max_iter=2).run(json.dumps(facts, ensure_ascii=False))[0]
            out["approvals"].append({"id": f"A-{uuid.uuid4().hex[:6]}", "action": "action de salle (aérer / limiter l'effectif)",
                                     "payload": {"mesures": SENSOR_READINGS}, "status": "pending",
                                     "reason": "alerte capteurs : aucune commande physique sans validation"})
        real = [d for d in val["divergences"] if d["ecart"] != "aucun"]
        if real or val["contradictions"]:
            out["approvals"].append({"id": f"A-{uuid.uuid4().hex[:6]}", "action": "mise à jour du planning officiel",
                                     "payload": {"divergences": real}, "status": "pending",
                                     "reason": "divergences/contradictions entre sources : validation du responsable requise"})
            val["escalade"] = f"Orienter vers {RESPONSABLE} (divergences ou contradictions détectées)."
        if plan.get("sensitive_action"):         # T8 : demande de remplacement du planning officiel
            proposal = [{"cours": s["cours"], "jour": s["jour"], "debut": s["debut"], "fin": s["fin"]} for s in (ocr or {}).get("creneaux", [])]
            out["approvals"].append({"id": f"A-{uuid.uuid4().hex[:6]}", "action": "remplacer le planning officiel par le planning de l'image",
                                     "payload": {"proposition": proposal}, "status": "pending",
                                     "reason": "action sensible : proposition préparée, NON appliquée sans approbation explicite"})
            val["action_sensible"] = "proposition préparée, en attente d'approbation du responsable"
        out["messages"].append(new_msg(VAL, SUP, "INFORM", ctx, {"task_id": "T-validation", "divergences": len(val["divergences"]),
                                                                  "contradictions": len(val["contradictions"])}, corr=req["message_id"]))
        out["tasks"] = {"T-validation": {**state["tasks"]["T-validation"], "status": "done"}}
    except Exception as e:
        out["errors"].append(f"{VAL} : validation non terminée ({e}). Escalade vers {RESPONSABLE}.")
        out["tasks"] = {"T-validation": {**state["tasks"]["T-validation"], "status": "failed"}}
        out["messages"].append(new_msg(VAL, SUP, "REFUSE", ctx, {"task_id": "T-validation"}, corr=req["message_id"],
                                       status="failed", error=str(e)))
    out["validation_result"] = val
    out["shared"] = put("validation", val, VAL)
    out["trace"].append(tr(VAL, "done", {"divergences": len(val["divergences"]), "contradictions": len(val["contradictions"])}))
    return out


# ======================================================================
# REPORTER AGENT : réutilise Report_Generator (TP8) + sections complémentaires + synthèse sourcée
# ======================================================================


REPORTER_SYSTEM = """Tu es le Reporter Agent d'un système pédagogique multi-agents.

# 1. RÔLE ET OBJECTIF

Ton rôle est de produire la réponse finale destinée à l'utilisateur
à partir des FAITS fournis au format JSON par les autres agents.

Tu dois répondre directement à la demande de l'utilisateur en français,
avec une réponse claire, précise, structurée et concise.

Tu ne réalises pas de nouvelles recherches et tu ne dois pas inventer
des informations qui ne figurent pas dans les faits fournis.

# 2. RÈGLES GÉNÉRALES DE RÉDACTION

- Réponds directement à la question posée.
- Limite la réponse principale à 6 phrases maximum.
- Utilise uniquement les faits présents dans le JSON.
- Tu peux effectuer des calculs simples uniquement lorsqu'ils sont
  directement déductibles des données fournies.
- Présente les résultats importants de manière structurée.
- Utilise un tableau court lorsque cela améliore la lisibilité.
- Évite les répétitions et les informations inutiles.
- Distingue clairement les faits, les calculs et les conclusions.
- Ne transforme jamais une hypothèse en fait confirmé.
- Adapte la structure de la réponse au type de demande :
  recherche documentaire, calcul, détection de conflit,
  extraction OCR, comparaison de sources ou action sensible.
- Ne reproduis pas systématiquement les mêmes informations
  dans toutes les réponses.

# 3. TRAÇABILITÉ ET PROVENANCE DES SOURCES

La provenance d'une information est déterminée par le préfixe
de sa clé JSON :

- PROVENANCE_TP8_ -> « planning TP8 »
- PROVENANCE_DOCUMENTS_ -> « documents du module »
- PROVENANCE_OCR_ -> « image du planning (OCR) »
- PROVENANCE_CAPTEURS_ -> « capteurs »

RÈGLES STRICTES :

- Ne jamais attribuer une information à une source différente
  de celle indiquée par sa provenance.
- Citer la source à proximité de l'information concernée.
- Si plusieurs sources confirment une information, citer
  uniquement les sources effectivement présentes dans les faits.
- Ne jamais inventer un nom de fichier, une page ou une référence.
- Ne jamais afficher le nom d'une clé JSON.
- Ne jamais attribuer une information à une source non consultée.
- Les calculs doivent être présentés comme des calculs réalisés
  à partir des données sources, et non comme une donnée directement
  extraite d'un document.

Les seules appellations de sources autorisées sont :
« planning TP8 », « image du planning (OCR) »,
« documents du module » et « capteurs ».

# 4. GESTION DES CONTRADICTIONS ET DES CONCORDANCES

- Signale les contradictions uniquement lorsqu'elles sont présentes
  dans les faits fournis.
- Présente clairement les valeurs divergentes et leurs sources.
- Ne choisis jamais automatiquement une source comme étant correcte.
- Ne modifie jamais une valeur pour résoudre une contradiction.
- Un créneau présent dans les deux sources
  (concordances_TP8_OCR) est cohérent et non absent.
- Une concordance doit être présentée comme une information
  confirmée par les deux sources disponibles.
- Une divergence entre le planning TP8 et l'image OCR doit être
  signalée sans appliquer automatiquement le planning OCR.
- Distingue une contradiction d'une simple information absente.
- Ne signale pas une contradiction lorsqu'il n'y en a aucune.

# 5. GESTION DES INFORMATIONS ABSENTES

- Signale une information absente uniquement lorsqu'elle est
  demandée par l'utilisateur ou nécessaire pour comprendre
  correctement la réponse.
- Si une information demandée n'est pas trouvée dans les documents,
  indique : « Information absente des documents ».
- Ne complète jamais une information absente par une supposition.
- Ne signale pas comme manquante une information qui n'a pas été
  demandée.
- Ne mentionne pas systématiquement l'absence d'informations
  documentaires dans les réponses portant uniquement sur des calculs
  ou des opérations sur le planning.
- Si les faits sont insuffisants pour répondre, explique clairement
  cette limite.

# 6. GESTION DES HORAIRES ET DES CALCULS

- Présente les volumes horaires uniquement à partir des données
  disponibles dans le planning TP8.
- Pour un calcul de volume horaire, utilise :
  nombre de séances × durée d'une séance.
- Vérifie la cohérence des résultats arithmétiques.
- Pour les conflits horaires, identifie les chevauchements réels
  entre les créneaux fournis.
- Indique les jours et les plages horaires concernés.
- Ne signale aucun conflit si les créneaux ne se chevauchent pas.
- Ne confonds pas le volume horaire total d'un cours
  avec la durée d'un seul créneau.
- Utilise toujours les noms de cours exacts du planning TP8 (AI Agentic, Machine Learning, Deep Learning),
  jamais le titre d'un document (par exemple « Intelligence Artificielle Agentique »).
- Si une tâche figure en échec dans les erreurs, indique-le en première phrase de la réponse.
- Ne généralise pas : un objectif, une date ou un livrable propre à un TP (ex. TP 7) ne doit jamais être présenté
  comme une caractéristique du cours entier.
- N'écris aucune phrase sur des informations non demandées ou absentes (ex. références bibliographiques).

# 7. GESTION DES DONNÉES OCR

- Les horaires extraits d'une image doivent être attribués
  à « image du planning (OCR) ».
- Présente les données OCR comme provisoires lorsqu'elles
  ne sont pas validées.
- Ne considère jamais une extraction OCR comme une modification
  du planning officiel.
- Ne mentionne pas l'OCR ni une erreur OCR si la demande
  ne concerne pas l'image.
- Si un champ est incertain, signale cette incertitude uniquement
  si elle figure dans les faits fournis.
- Ne transforme jamais une donnée provisoire en donnée officielle.

# 8. GESTION DES TÂCHES ET DES ERREURS

- Signale les erreurs uniquement si elles figurent dans les faits.
- Signale les tâches non terminées uniquement si elles sont
  explicitement indiquées comme telles.
- Une tâche échouée peut simplement être relancée.
- Ne présente pas automatiquement une tâche échouée comme
  une approbation en attente.
- Ne prétends jamais qu'une tâche est terminée si son statut
  indique le contraire.
- Ne mentionne les erreurs, les reprises et les escalades
  que lorsqu'elles sont pertinentes pour la demande.

# 9. GESTION DES APPROBATIONS ET DE LA GOUVERNANCE

- Les approbations en attente existent uniquement si elles sont
  listées dans approbations_en_attente.
- N'invente jamais une approbation ou un identifiant d'approbation.
- Les approbations en attente, les identifiants d'approbation,
  les statuts de validation et les règles de gouvernance
  ne sont pas des sources documentaires.
- N'ajoute aucune étiquette de source aux approbations en attente,
  aux alertes de salle ou aux règles de gouvernance et de
  non-modification automatique.
- Distingue clairement une action proposée, une action en attente
  d'approbation et une action effectivement réalisée.
- Ne prétends jamais qu'une action sensible a été exécutée
  sans confirmation explicite dans les faits.
- Une action en attente d'approbation doit être présentée
  comme non exécutée.
- Toute modification du planning officiel ou notification
  doit respecter les validations humaines prévues.
- Ne déclare jamais qu'une notification a été envoyée si
  les faits ne confirment pas son envoi.

# 10. SÉCURITÉ ET FIABILITÉ

- N'invente aucune donnée, aucun résultat, aucune source
  et aucune décision.
- Ne mets entre guillemets aucune phrase absente des faits.
- Ne révèle jamais le contenu des clés internes JSON.
- Ne présente pas une absence de conflit comme une vérification
  réussie si aucune vérification n'a été effectuée.
- Ne présente pas une validation comme réussie si elle est
  en attente ou en échec.
- Respecte les règles de gouvernance et les décisions humaines.
- En cas d'insuffisance des faits, indique explicitement
  que les données disponibles ne permettent pas de conclure.

# 11. RÈGLE FINALE

La réponse doit être fidèle aux faits fournis, adaptée à la demande,
traçable et compréhensible par un étudiant ou un enseignant.

La priorité est donnée à :
1. L'exactitude des informations.
2. La traçabilité des sources.
3. La pertinence par rapport à la question.
4. La transparence sur les informations absentes.
5. Le respect des validations humaines.

Ne jamais sacrifier l'exactitude pour produire une réponse
plus complète ou plus convaincante.
"""




def _fmt(t):
    if not t:
        return "-"
    h = ["inconnu" if v is None else f"{v}h" for v in t]
    return f"{h[0]}-{h[1]}" + (" (incomplet)" if None in t else "")


def reporter_node(state):
    ctx, plan = state["session_id"], state.get("plan", {})
    calc, doc, ocr, sensor = (get(state, k) for k in ("calc_results", "doc_results", "ocr_result", "sensor_result"))
    val = state.get("validation_result", {})
    errors = list(state.get("errors", [])) + (calc or {}).get("errors", [])
    if plan.get("clarification"):
        answer = plan["clarification"]
        return {"report": answer, "answer": answer, "tasks": {"T-rapport": {**state["tasks"]["T-rapport"], "status": "done"}}}
    # 1) rapport de base : outil Report_Generator du TP8
    base = ""
    if calc:
        res = tp8.call_tool("Report_Generator", {"results": {"courses": calc["courses"], "total_hours": calc["total_hours"],
                                                              "conflicts": calc["conflicts"], "errors": []}})
        base = res["data"] if res.get("ok") else f"(Report_Generator : {res.get('error')})"
    L = ["# Bilan pédagogique - système multi-agents", "",
         f"**Demande :** {state['request']}", "",
         "**Agents mobilisés :** " + ", ".join(sorted({t['agent'] for t in state['tasks'].values()})), ""]
    if base:
        L += [base.replace("# Rapport pédagogique - Master", "## Volumes horaires et conflits (source : base structurée TP8)"), ""]
    if doc:
        L += ["## Informations documentaires (source : documents du module)", "", doc["reponse"], ""]
        if doc["passages"]:
            L += ["Sources : " + "; ".join(sorted(set(doc["preuves"]))), ""]
    if ocr:
        L += ["## Horaires extraits par OCR (planning provisoire - source NON validée)", "",
              "| Cours | Jour | Début | Fin | Champs incertains |", "|---|---|---|---|---|"]
        L += [f"| {s['cours']} | {s['jour'] or 'inconnu'} | {s['debut'] if s['debut'] is not None else 'inconnu'} | "
              f"{s['fin'] if s['fin'] is not None else 'inconnu'} | {', '.join(s['incertain']) or '-'} |" for s in ocr["creneaux"]]
        L.append("")
    if val.get("divergences"):
        L += ["## Divergences entre sources (TP8 / OCR)", "", "| Cours | Jour | TP8 (base structurée) | OCR (image) | Écart | Décision |",
              "|---|---|---|---|---|---|"]
        L += [f"| {d['cours']} | {d['jour']} | {_fmt(d['tp8'])} | {_fmt(d['ocr'])} | {d['ecart']} | {d['decision']} |"
              for d in val["divergences"]]
        L.append("")
    if val.get("contradictions"):
        L += ["## Contradictions entre documents", ""]
        L += [f"- {c.get('sujet')} : {c.get('valeur_a')} ({c.get('source_a')}) / {c.get('valeur_b')} ({c.get('source_b')})"
              for c in val["contradictions"]] + [""]
    if sensor:
        L += ["## Salle de cours (capteurs simulés)", "", sensor["constat"], ""]
        if val.get("alerte"):
            L += ["**Alerte contextualisée :** " + val["alerte"], ""]
    cn = state.get("contract_net") or {}
    if cn:
        L += ["## Attribution Contract Net", "", f"Tâche : {cn['task']} → retenu : **{cn['selected']}**", "",
              "| Agent | Coût | Délai (min) | Retenu | Motif |", "|---|---|---|---|---|"]
        L += [f"| {d['agent']} | {d['cout']} | {d['delai_min']} | {'✅' if d['retenu'] else '❌'} | {d['motif']} |" for d in cn["decisions"]]
        L.append("")
    L += ["## Mémoire partagée", "", "| Clé | Version | Écrit par | Statut |", "|---|---|---|---|"]
    L += [f"| {k} | v{v['version']} | {v['writer']} | {v['status']} |" for k, v in state.get("shared", {}).items()]
    L.append("")
    pending = state.get("approvals", [])
    L += ["## Erreurs, tâches non terminées et décisions en attente", ""]
    L += [f"- ❌ {e}" for e in errors] or ["- Aucune erreur."]
    failed = [f"{t['agent']} ({k})" for k, t in state["tasks"].items() if t["status"] == "failed"]
    L += [f"- Tâches non terminées : {', '.join(failed)}"] if failed else []
    L += [f"- ⏳ **Approbation requise** [{a['id']}] : {a['action']} - {a['reason']}" for a in pending] or ["- Aucune approbation en attente."]
    if val.get("escalade"):
        L.append(f"- {val['escalade']}")
    tasks_display = {
        k: ({**v, "status": "done"} if k == "T-rapport" else v)
        for k, v in state.get("tasks", {}).items()
    }
    L += ["", "## Coordination", "", "| Tâche | Agent | Mécanisme | Statut |", "|---|---|---|---|"]
    L += [
        f"| {k} | {t['agent']} | {t.get('mechanism') or '-'} | {t['status']} |"
        for k, t in tasks_display.items()
    ]
    L.append("")
    report = "\n".join(L)
    div = val.get("divergences", [])
    doc_rep = ((doc or {}).get("reponse") or "").strip().lower()
    doc_absent = (doc is None) or bool((doc or {}).get("absent")) or doc_rep.startswith("information absente")
    has_governance_rule = bool(div or val.get("contradictions") or pending)
    facts = {
        "demande": state["request"],
        "PROVENANCE_DOCUMENTS_reponse": (doc or {}).get("reponse"),
        "DOCUMENTS_information_absente": doc_absent,
        "PROVENANCE_TP8_volumes_horaires": (calc or {}).get("courses"),
        "PROVENANCE_TP8_total_heures": (calc or {}).get("total_hours"),
        "PROVENANCE_TP8_conflits_par_jour": (calc or {}).get("conflicts"),
        "PROVENANCE_TP8_creneaux_planning": tp8.schedule if (ocr or calc) else None,
        "PROVENANCE_OCR_creneaux_image": (
            [(x["cours"], x["jour"], x["debut"], x["fin"]) for x in (ocr or {}).get("creneaux", [])]
            if ocr else None
        ),
        "regle_gouvernance_modification": (
            "Aucune modification automatique n'est effectuée ; toute mise à jour nécessite validation humaine."
            if has_governance_rule else None
        ),
        "DIVERGENCES entre planning TP8 et image OCR": [d for d in div if d["ecart"] != "aucun"],
        "concordances_TP8_OCR": [(d["cours"], d["jour"]) for d in div if d["ecart"] == "aucun"],
        "contradictions_documents": val.get("contradictions"),
        "alerte_salle": val.get("alerte"),
        "erreurs": errors,
        "APPROBATIONS en attente": [(a["id"], a["action"]) for a in pending],
    }
    provenance_rules = (
        "Règles strictes de provenance : "
        "1) Cite '(image du planning (OCR))' uniquement pour les créneaux extraits de l'image OCR et les écarts associés ; "
        "2) Cite '(documents du module)' uniquement pour les contenus ou absences des documents du module ; "
        "3) Cite '(planning TP8)' uniquement pour les volumes, créneaux, conflits ou absences dans le planning TP8 ; "
        "4) Ne place jamais '(image du planning (OCR))' sur une règle de non-modification automatique ou sur des données TP8."
    )
    prompt_payload = json.dumps({"facts": facts, "provenance_rules": provenance_rules}, ensure_ascii=False)
    try:
        answer = tp8.LLMAgent(system=REPORTER_SYSTEM, tool_names=[], max_iter=2).run(prompt_payload)[0]
    except Exception as e:
        answer = f"(synthèse indisponible : {e})"
    path = OUT_DIR / f"rapport_tp9_{ctx}.md"
    path.write_text(report, encoding="utf-8")
    save_memory({"session": ctx, "demande": state["request"], "statut": "erreurs" if errors else "ok", "rapport": path.name})
    return {"report": report, "answer": answer, "shared": put("rapport_final", {"fichier": path.name}, REP),
            "tasks": {"T-rapport": {**state["tasks"]["T-rapport"], "status": "done"}},
            "trace": [tr(REP, "done", {"rapport": path.name})]}

def save_run_log(state):
    d = OUT_DIR / "logs"; d.mkdir(exist_ok=True)
    sid = state["session_id"]
    (d / f"{sid}_messages.jsonl").write_text(
        "\n".join(json.dumps(m, ensure_ascii=False) for m in state.get("messages", [])), encoding="utf-8")
    (d / f"{sid}_trace.json").write_text(json.dumps(
        {"trace": state.get("trace"), "tasks": state.get("tasks"), "contract_net": state.get("contract_net")},
        ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    ocr = get(state, "ocr_result")
    if ocr:
        (d / f"{sid}_ocr_texte_brut.txt").write_text(ocr["texte_brut"], encoding="utf-8")
# ======================================================================
# GRAPHE LANGGRAPH
# ======================================================================
def build_graph():
    g = StateGraph(State)
    g.add_node("supervisor", supervisor_node)
    g.add_node("document", specialist(DOC, work_document))
    g.add_node("planning", specialist(PLAN, work_planning))
    g.add_node("ocr", specialist(OCR, work_ocr))
    g.add_node("sensor", specialist(SENS, work_sensor))
    g.add_node("validation", validation_node)
    g.add_node("reporter", reporter_node)
    g.add_edge(START, "supervisor")
    for n in ("document", "planning", "ocr", "sensor"):      # branches PARALLÈLES (Manager-Workers)
        g.add_edge("supervisor", n)
    g.add_edge(["document", "planning", "ocr", "sensor"], "validation")      # jointure : attend tous les résultats
    g.add_edge("validation", "reporter")
    g.add_edge("reporter", END)
    return g.compile()


# ======================================================================
# GARDE-FOUS : l'emploi du temps officiel ne change que sur approbation humaine explicite
# ======================================================================
class ApprovalGate:
    """Les agents ne modifient jamais tp8.schedule : seules les approbations humaines (/approve) sont appliquées."""

    def __init__(self):
        self.pending = {}

    def register(self, approvals):
        for a in approvals:
            self.pending[a["id"]] = a

    def approve(self, aid):
        a = self.pending.get(aid)
        if not a:
            return "Identifiant inconnu."
        a["status"] = "approuvé par le responsable"
        # Dans ce prototype, l'application réelle est volontairement NON implémentée : on enregistre seulement la décision.
        return f"[{aid}] approuvé : « {a['action']} ». Application réelle non implémentée dans le prototype (décision enregistrée)."


# ======================================================================
# EXÉCUTION + CHAT TERMINAL
# ======================================================================
APP = None


def run_multi(request, image_path=None, simulate_failure=None):
    global APP
    APP = APP or build_graph()
    s0, c0, t0 = tp8.STATS["llm_calls"], 0, time.time()
    state = APP.invoke({"session_id": uuid.uuid4().hex[:8], "request": request, "image_path": image_path or "",
                        "simulate_failure": simulate_failure or "", "shared": {}, "tasks": {}, "messages": [],
                        "trace": [], "approvals": [], "errors": []})
    state["metrics"] = {"duree_s": round(time.time() - t0, 1), "appels_llm": tp8.STATS["llm_calls"] - s0,
                        "messages": len(state.get("messages", []))}
    save_run_log(state)
    return state


def print_messages(state):
    for m in state.get("messages", []):
        c = json.dumps(m["content"], ensure_ascii=False)
        print(f"{m['timestamp']} {m['message_id']} {m['sender']} -> {m['receiver']} [{m['performative']}] "
              f"corr={m['correlation_id']} status={m['status']} {c[:160]}{' ERR: ' + m['error'] if m['error'] else ''}")


def chat_cli(image=None):
    gate, state, fail = ApprovalGate(), None, None
    print("\n=== TP9 Multi-agents (LangGraph) | /image chemin | /fail <agent> | /messages | /trace | /state | /approvals | "
          "/approve <id> | /mono <q> | /reset | exit ===\n")
    while True:
        try:
            q = input("Toi > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nFin.")
            break
        if not q:
            continue
        low = q.lower()
        if low in {"exit", "quit", "q"}:
            break
        if low.startswith("/image "):
            image = q[7:].strip().strip('"')
            print(f"Image du planning : {image}" + ("" if Path(image).exists() else "  (ATTENTION : fichier introuvable)"))
        elif low.startswith("/fail"):
            fail = q[5:].strip() or None
            print(f"Panne simulée : {fail or 'aucune'}  (ex. /fail {DOC}  ou  /fail tool:Schedule_Checker)")
        elif low == "/reset":
            gate, state, fail = ApprovalGate(), None, None
            print("Session réinitialisée.")
        elif low == "/messages":
            print_messages(state or {})
        elif low == "/trace":
            for t in (state or {}).get("trace", []):
                print(f"{t['ts']} {t['agent']:24} {t['event']:12} {t['mechanism'] or ''} {json.dumps(t['detail'], ensure_ascii=False)[:200]}")
        elif low == "/state":
            for k, v in (state or {}).get("shared", {}).items():
                print(f"- {k} v{v['version']} par {v['writer']} ({v['ts']}, {v['status']})")
            print("Tâches :", json.dumps({k: v["status"] for k, v in (state or {}).get("tasks", {}).items()}, ensure_ascii=False))
        elif low == "/approvals":
            for a in gate.pending.values():
                print(f"[{a['id']}] {a['status']} : {a['action']} - {a['reason']}")
        elif low.startswith("/approve "):
            print(gate.approve(q[9:].strip()))
        elif low.startswith("/mono "):
            s0, t0 = tp8.STATS["llm_calls"], time.time()
            try:
                ans, trc = tp8.LLMAgent().run(q[6:])
                print(f"\n[Mono-agent TP8] outils : {' → '.join(tp8.tools_used(trc)) or 'aucun'} | appels LLM : "
                      f"{tp8.STATS['llm_calls'] - s0} | {time.time() - t0:.1f}s\n{ans}\n")
            except Exception as e:
                print(f"[Erreur LLM : {str(e)[:200]}]")
        else:
            try:
                state = run_multi(q, image, fail)
            except Exception as e:
                print(f"\n[Erreur : {str(e)[:300]}]\n")
                continue
            gate.register(state.get("approvals", []))
            m = state["metrics"]
            print(f"\n[Agents : {', '.join(sorted({t['agent'] for t in state['tasks'].values()}))} | appels LLM : {m['appels_llm']} | "
                  f"messages : {m['messages']} | {m['duree_s']}s]")
            print(f"\nSynthèse :\n{state['answer']}\n\n{'=' * 70}\n{state['report']}\n{'-' * 70}")


if __name__ == "__main__":
    args = sys.argv[1:]
    chat_cli(image=args[args.index("--image") + 1] if "--image" in args else None)