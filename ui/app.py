"""Interface Streamlit de MaintiDoc (L1.5).

L'interface est un simple CLIENT de l'API FastAPI : elle n'accède jamais
directement à la base. Le contrôle d'accès reste donc entièrement côté serveur.

Lancement (l'API doit tourner) :
    uv run streamlit run ui/app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pour importer config.py

from config import settings  # noqa: E402

API_URL = os.environ.get("MAINTIDOC_API_URL", "http://localhost:8000")
TIMEOUT = httpx.Timeout(180.0, connect=5.0)

MODE_LABELS = {
    "depannage": "🔧 Dépannage — réponse recopiée du tableau constructeur",
    "generation": "✍️ Génération — réponse rédigée par le LLM",
    "aucune_source": "⛔ Aucune source accessible",
}

EXAMPLES = [
    "La pompe ne débite pas ou fait du bruit : quelles causes et quels remèdes ?",
    "Le palier de ma pompe Etanorm chauffe, que faire ?",
    "La pompe vibre beaucoup, pourquoi ?",
    "Comment stocker la pompe Etanorm FXV avant sa mise en service ?",
]


# ---------------------------------------------------------------- profils de démonstration

def demo_profiles() -> dict[str, str]:
    """Profils de démonstration lus dans API_KEYS (fichier .env).

    Pratique pour la démo locale : on change de profil pour montrer que les
    sources accessibles changent. En production, chaque utilisateur saisirait
    sa propre clé.
    """
    profiles: dict[str, str] = {}
    for entry in filter(None, (part.strip() for part in settings.api_keys.split(","))):
        parts = entry.split(":")
        if len(parts) == 3:
            key, name, role = parts
            profiles[f"{name} ({role})"] = key
    return profiles


# ---------------------------------------------------------------- appels à l'API

def api_get(path: str, key: str | None = None) -> httpx.Response:
    headers = {"X-API-Key": key} if key else {}
    return httpx.get(f"{API_URL}{path}", headers=headers, timeout=TIMEOUT)


def api_ask(key: str, question: str, top_k: int, doc_id: str | None) -> httpx.Response:
    payload = {"question": question, "top_k": top_k}
    if doc_id:
        payload["doc_id"] = doc_id
    return httpx.post(f"{API_URL}/ask", json=payload, headers={"X-API-Key": key}, timeout=TIMEOUT)


@st.cache_data(ttl=30, show_spinner=False)
def fetch_health() -> dict | None:
    try:
        return api_get("/health").json()
    except httpx.HTTPError:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def fetch_documents(key: str) -> list[dict] | None:
    try:
        response = api_get("/documents", key)
    except httpx.HTTPError:
        return None
    return response.json() if response.status_code == 200 else None


# ---------------------------------------------------------------- affichage d'une réponse

def show_answer(data: dict) -> None:
    st.caption(MODE_LABELS.get(data["mode"], data["mode"]))
    st.markdown(data["answer"])

    if data.get("invalid_citations"):
        st.warning("Citations non vérifiées : " + ", ".join(data["invalid_citations"]))
    if data.get("repaired_citations"):
        st.info("Citations corrigées automatiquement : " + ", ".join(data["repaired_citations"]))

    cols = st.columns(3)
    cols[0].metric("Citations valides", len(data.get("citations", [])))
    cols[1].metric("Sources", len(data.get("sources", [])))
    cols[2].metric("Durée", f"{data['duration_s']:.1f} s")

    if data.get("selection"):
        with st.expander("Choix des symptômes (similarité sémantique)"):
            for part in data["selection"].split(" ; "):
                st.text(part.strip())

    with st.expander(f"Sources utilisées ({len(data.get('sources', []))})"):
        for source in data.get("sources", []):
            st.markdown(
                f"**{source['reference']}** — {source.get('section') or 'section inconnue'}  \n"
                f"`{source['chunk_type']}` · accès `{source['niveau_acces']}` · distance {source['distance']:.3f}"
            )
            st.caption(source["extrait"] + ("…" if len(source["extrait"]) >= 300 else ""))
            st.divider()

    st.caption(f"Réponse calculée pour {data['user']} (rôle : {data['role']}).")


# ---------------------------------------------------------------- page

st.set_page_config(page_title="MaintiDoc", page_icon="🔧", layout="wide")
st.title("🔧 MaintiDoc")
st.caption(
    "Assistant documentaire pour techniciens de maintenance — réponses fondées sur la "
    "documentation, avec références vérifiables. Ne pilote aucun équipement."
)

with st.sidebar:
    st.header("Connexion")
    profiles = demo_profiles()
    options = list(profiles) + ["Autre clé…"]
    # Profil technicien par défaut : c'est l'utilisateur cible de MaintiDoc.
    default = next((i for i, o in enumerate(options) if "(technicien)" in o), 0)
    choice = st.selectbox("Profil", options, index=default)
    api_key = profiles.get(choice) or st.text_input("Clé d'API", type="password")

    st.header("Options")
    top_k = st.slider("Passages récupérés", 1, 10, 5)

    documents = fetch_documents(api_key) if api_key else None
    doc_filter = None
    if documents is None:
        st.error("Clé refusée ou API injoignable.")
    else:
        labels = {"Tout le corpus": None} | {f"{d['doc_id']} — {d['titre'][:40]}": d["doc_id"] for d in documents}
        doc_filter = labels[st.selectbox("Limiter à un document", list(labels))]
        with st.expander(f"Documents accessibles ({len(documents)})"):
            for d in documents:
                st.text(f"{d['doc_id']}  [{d['niveau_acces']}]  {d['titre'][:45]}")

    st.header("État du système")
    health = fetch_health()
    if health is None:
        st.error(f"API injoignable ({API_URL})")
    else:
        icon = "🟢" if health["status"] == "ok" else "🟠"
        st.write(f"{icon} API : {health['status']}")
        st.write(f"Base : {health['database']} · Ollama : {health['ollama']}")
        for model, available in health["models"].items():
            st.write(f"{'✅' if available else '❌'} {model}")

    if st.button("Effacer la conversation"):
        st.session_state.history = []

if "history" not in st.session_state:
    st.session_state.history = []

if not st.session_state.history:
    st.subheader("Exemples de questions")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state.pending = example

for item in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(item["question"])
    with st.chat_message("assistant"):
        if "error" in item:
            st.error(item["error"])
        else:
            show_answer(item["data"])

question = st.chat_input("Décrivez le problème ou posez votre question…") or st.session_state.pop("pending", None)

if question:
    if not api_key:
        st.error("Choisissez un profil ou saisissez une clé d'API.")
    else:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Recherche dans la documentation…"):
                try:
                    response = api_ask(api_key, question, top_k, doc_filter)
                    if response.status_code == 200:
                        item = {"question": question, "data": response.json()}
                        show_answer(item["data"])
                    else:
                        detail = response.json().get("detail", response.text)
                        item = {"question": question, "error": f"Erreur {response.status_code} : {detail}"}
                        st.error(item["error"])
                except httpx.HTTPError as exc:
                    item = {"question": question, "error": f"API injoignable : {exc}"}
                    st.error(item["error"])
        st.session_state.history.append(item)
