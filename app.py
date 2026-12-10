"""
app.py - Version simple : vous posez une question, le système multi-agents (TP9) répond.
Lancement :  streamlit run app.py
"""
from pathlib import Path

import streamlit as st

import tp9

st.set_page_config(page_title="Assistant pédagogique multi-agents", page_icon="🎓")
BASE = Path(__file__).parent
UPLOADS = BASE / "outputs" / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
DEFAULT_IMAGE = BASE / "planning_test.png"          # planning provisoire (annexe A), utilisé s'il existe

if "history" not in st.session_state:
    st.session_state.history = []
if "gate" not in st.session_state:
    st.session_state.gate = tp9.ApprovalGate()

st.title("🎓 Assistant pédagogique")

# Image du planning : utilisée automatiquement si la question concerne le planning scanné
with st.sidebar:
    up = st.file_uploader("Image du planning (facultatif)", type=["png", "jpg", "jpeg"])
    st.subheader("Approbations en attente")
    for a in list(st.session_state.gate.pending.values()):
        st.write(f"**[{a['id']}]** {a['action']} : {a['status']}")
        if a.get("status") == "pending" and st.button(f"Approuver {a['id']}", key=a["id"]):
            st.info(st.session_state.gate.approve(a["id"]))
            st.rerun()

image = str(DEFAULT_IMAGE) if DEFAULT_IMAGE.exists() else None
if up:
    image = str(UPLOADS / up.name)
    Path(image).write_bytes(up.getvalue())

for h in st.session_state.history:
    with st.chat_message("user"):
        st.write(h["q"])
    with st.chat_message("assistant"):
        st.write(h["answer"])
        if h.get("report"):
            with st.expander("Voir le rapport détaillé"):
                st.markdown(h["report"])

q = st.chat_input("Posez votre question…")
if q:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        with st.spinner("Réflexion en cours…"):
            try:
                state = tp9.run_multi(q, image)
                st.session_state.gate.register(state.get("approvals", []))
                answer, report = state["answer"], state["report"]
            except Exception as e:
                answer, report = f"Erreur : {str(e)[:300]}", None
        st.write(answer)
        if report:
            with st.expander("Voir le rapport détaillé"):
                st.markdown(report)
    st.session_state.history.append({"q": q, "answer": answer, "report": report})
    st.rerun()