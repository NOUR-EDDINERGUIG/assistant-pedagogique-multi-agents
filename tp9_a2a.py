"""
tp9_a2a.py - C.3 : échange A2A RÉELLEMENT exécuté entre le Supervisor Agent (client) et le Document Agent (serveur distant).
Implémentation minimale du protocole A2A avec la bibliothèque standard (aucune installation) :
  - découverte : GET  /.well-known/agent.json  -> Agent Card (nom, url, capacités / skills)
  - tâche      : POST /a2a  (JSON-RPC 2.0, méthode "tasks/send") -> tâche avec statut et artefact retourné
Chaque échange est conservé dans outputs/a2a_log.jsonl (preuve).

Usage :
  python tp9_a2a.py serve                     -> lance le Document Agent distant (port 8765)
  python tp9_a2a.py call "Évaluation du module ?"   -> le superviseur découvre l'agent et lui envoie la tâche
  python tp9_a2a.py demo "..."                -> serveur + appel dans le même processus
"""
import json, sys, threading, time, urllib.request, uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 8765
URL = f"http://127.0.0.1:{PORT}"
LOG = Path(__file__).parent / "outputs" / "a2a_log.jsonl"
LOG.parent.mkdir(exist_ok=True)

AGENT_CARD = {
    "name": "Document Agent",
    "description": "Recherche documentaire sourcée dans les supports du module (documents, sections, versions).",
    "url": f"{URL}/a2a",
    "version": "1.0",
    "capabilities": {"streaming": False},
    "skills": [{"id": "recherche_documentaire", "name": "Recherche documentaire",
                "description": "Retourne les passages utiles avec document, section, version et statut."}],
}


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _log(entry):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": _now(), **entry}, ensure_ascii=False) + "\n")


def default_handler(question):
    """Travail réel du Document Agent (même code que dans le graphe : tp9.work_document)."""
    import tp9
    result, _, _ = tp9.work_document(
        {"_local": True},
        {"content": {"question": question, "task_id": "t-a2a"}},
    )
    return {
        "reponse": result["reponse"],
        "passages": result["passages"],
        "preuves": result["preuves"],
        "absent": result["absent"],
    }


def make_server(handler=default_handler, port=PORT):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/.well-known/agent.json":
                self._send(200, AGENT_CARD)
            else:
                self._send(404, {"error": "inconnu"})

        def do_POST(self):
            if self.path != "/a2a":
                return self._send(404, {"error": "inconnu"})
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            p = req.get("params", {})
            tid = p.get("id") or f"t-{uuid.uuid4().hex[:6]}"
            if req.get("method") != "tasks/send":
                return self._send(200, {"jsonrpc": "2.0", "id": req.get("id"), "error": {"code": -32601, "message": "méthode inconnue"}})
            text = " ".join(x.get("text", "") for x in p.get("message", {}).get("parts", []) if x.get("type", "text") == "text")
            try:
                payload = handler(text)
                task = {"id": tid, "status": {"state": "completed", "timestamp": _now()},
                        "artifacts": [{"name": "passages", "parts": [{"type": "data", "data": payload}]}]}
            except Exception as e:
                task = {"id": tid, "status": {"state": "failed", "timestamp": _now(), "message": str(e)[:200]}, "artifacts": []}
            _log({"direction": "serveur", "task_id": tid, "question": text, "etat": task["status"]["state"]})
            self._send(200, {"jsonrpc": "2.0", "id": req.get("id"), "result": task})

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), H)


_SERVER = None


def start_server_thread(handler=default_handler, port=PORT):
    """Démarre le serveur dans un thread (une seule fois par processus)."""
    global _SERVER
    if _SERVER is None:
        _SERVER = make_server(handler, port)
        threading.Thread(target=_SERVER.serve_forever, daemon=True).start()
    return _SERVER


def discover(base=URL):
    with urllib.request.urlopen(f"{base}/.well-known/agent.json", timeout=10) as r:
        return json.loads(r.read())


def send_task(question, base=URL, timeout=180):
    """Le superviseur envoie une tâche à l'agent distant et récupère l'artefact."""
    card = discover(base)
    body = {"jsonrpc": "2.0", "id": uuid.uuid4().hex[:6], "method": "tasks/send",
            "params": {"id": f"t-{uuid.uuid4().hex[:6]}",
                       "message": {"role": "user", "parts": [{"type": "text", "text": question}]}}}
    req = urllib.request.Request(card["url"], data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read())
    task = resp["result"]
    out = {"agent_distant": card["name"], "capacite": [s["id"] for s in card["skills"]], "agent_card": card,
           "tache_envoyee": body["params"], "statut": task["status"]["state"],
           "artefact_retourne": task["artifacts"][0] if task["artifacts"] else None, "duree_s": round(time.time() - t0, 1)}
    _log({"direction": "client (Supervisor Agent)", "task_id": body["params"]["id"], "question": question, "etat": out["statut"]})
    return out


def demo(question):
    start_server_thread()
    time.sleep(0.3)
    return send_task(question)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["serve"]:
        print(f"Document Agent (A2A) sur {URL} - Agent Card : {URL}/.well-known/agent.json")
        make_server().serve_forever()
    elif a[:1] == ["call"]:
        print(json.dumps(send_task(" ".join(a[1:]) or "Comment est évalué le module ?"), ensure_ascii=False, indent=2))
    elif a[:1] == ["demo"]:
        print(json.dumps(demo(" ".join(a[1:]) or "Comment est évalué le module ?"), ensure_ascii=False, indent=2))
    else:
        print(__doc__)
