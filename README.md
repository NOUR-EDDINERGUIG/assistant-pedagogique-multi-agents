# TP9 – Assistant pédagogique multi-agents

Application Streamlit : un système multi-agents (LangGraph) répond à des questions sur les cours, à partir des documents du dossier `docs/` et d'outils (TP8).

## Installation

```bash
git clone https://github.com/<votre-compte>/<votre-repo>.git
cd <votre-repo>
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # puis renseigner LLM_API_KEY
```

Clé Groq : https://console.groq.com/keys

## Lancement

```bash
streamlit run app.py
```

Autres modules : `python tp9_a2a.py` (serveur A2A), `python tp9_mcp_server.py` (serveur MCP, stdio).
