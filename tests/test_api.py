"""Tests de l'API MaintiDoc (L1.6) — sans base ni LLM.

La base PostgreSQL et le service RAG sont remplacés par des doublures,
ce qui permet de tester l'authentification et le contrôle d'accès
rapidement et de façon reproductible.

Lancement : uv run pytest -v
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import api.main as main
from api.auth import get_users, parse_api_keys
from rag.service import RAGResponse
from retrieval.vector_store import SearchResult, allowed_levels

KEYS = {
    "cle-public": ("visiteur", "public"),
    "cle-tech": ("tech1", "technicien"),
    "cle-chef": ("chef1", "chef_equipe"),
}

DOCUMENTS = [
    {"doc_id": "P001", "titre": "Guide DOE", "famille": "pompe", "equipement": "x", "langue": "en",
     "niveau_acces": "public", "pages": 122},
    {"doc_id": "P008", "titre": "KSB Etanorm FXV", "famille": "pompe", "equipement": "y", "langue": "fr",
     "niveau_acces": "technicien", "pages": 61},
    {"doc_id": "P011", "titre": "Notice Grundfos", "famille": "pompe", "equipement": "z", "langue": "fr",
     "niveau_acces": "chef_equipe", "pages": 22},
]


class FakeStore:
    def ping(self) -> bool:
        return True

    def list_documents(self, role: str) -> list[dict]:
        levels = allowed_levels(role)
        return [d for d in DOCUMENTS if d["niveau_acces"] in levels]


class FakeRAG:
    """Enregistre le rôle reçu pour vérifier qu'il vient bien de la clé."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def answer(self, question: str, role: str, top_k: int, doc_id: str | None) -> RAGResponse:
        self.calls.append({"question": question, "role": role, "top_k": top_k, "doc_id": doc_id})
        source = SearchResult(
            id="P008-p51-incident-0", doc_id="P008", page=51, section="8 Incidents", chunk_type="incident",
            niveau_acces="technicien", langue="fr", famille="pompe", equipement="y",
            content="Dépannage - Symptôme : Température du palier trop élevée", content_hash="h", distance=0.3,
        )
        return RAGResponse(
            question=question, answer="Symptôme : ... [P008, p.51]", sources=[source], mode="depannage",
            citations=["[P008, p.51]"], duration_s=1.0,
        )


@pytest.fixture
def client(monkeypatch):
    raw = ",".join(f"{k}:{name}:{role}" for k, (name, role) in KEYS.items())
    monkeypatch.setattr(main.settings, "api_keys", raw)
    get_users.cache_clear()
    monkeypatch.setattr(main, "VectorStore", FakeStore)
    monkeypatch.setattr(main, "RAGService", FakeRAG)
    with TestClient(main.app) as test_client:
        yield test_client
    get_users.cache_clear()


# --- Authentification -------------------------------------------------------------

def test_ask_sans_cle_refuse(client):
    response = client.post("/ask", json={"question": "Le palier chauffe"})
    assert response.status_code == 401


def test_ask_cle_invalide_refuse(client):
    response = client.post("/ask", json={"question": "Le palier chauffe"}, headers={"X-API-Key": "fausse"})
    assert response.status_code == 401


def test_documents_sans_cle_refuse(client):
    assert client.get("/documents").status_code == 401


def test_health_sans_cle_autorise(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["database"] == "ok"


# --- Contrôle d'accès ----------------------------------------------------------------

@pytest.mark.parametrize(
    "key, expected",
    [
        ("cle-public", {"P001"}),
        ("cle-tech", {"P001", "P008"}),
        ("cle-chef", {"P001", "P008", "P011"}),
    ],
)
def test_documents_filtres_par_role(client, key, expected):
    response = client.get("/documents", headers={"X-API-Key": key})
    assert response.status_code == 200
    assert {d["doc_id"] for d in response.json()} == expected


def test_role_vient_de_la_cle_et_pas_du_client(client):
    # Le client tente d'imposer un rôle plus élevé : il doit être ignoré.
    response = client.post(
        "/ask",
        json={"question": "Le palier chauffe", "role": "chef_equipe"},
        headers={"X-API-Key": "cle-public"},
    )
    assert response.status_code == 200
    assert main.app.state.rag.calls[-1]["role"] == "public"
    assert response.json()["role"] == "public"


# --- Validation et format de réponse ------------------------------------------------

def test_ask_reponse_complete(client):
    response = client.post(
        "/ask",
        json={"question": "Le palier chauffe", "doc_id": "P008", "top_k": 3},
        headers={"X-API-Key": "cle-tech"},
    )
    body = response.json()
    assert response.status_code == 200
    assert body["mode"] == "depannage"
    assert body["citations"] == ["[P008, p.51]"]
    assert body["sources"][0]["reference"] == "[P008, p.51]"
    assert main.app.state.rag.calls[-1] == {
        "question": "Le palier chauffe", "role": "technicien", "top_k": 3, "doc_id": "P008",
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},                          # question vide
        {"question": "ok", "top_k": 50},           # top_k trop grand
        {"question": "Le palier", "doc_id": "../etc"},  # doc_id mal formé
    ],
)
def test_ask_entree_invalide(client, payload):
    response = client.post("/ask", json=payload, headers={"X-API-Key": "cle-tech"})
    assert response.status_code == 422


# --- Configuration ---------------------------------------------------------------------

def test_api_keys_role_inconnu_refuse():
    with pytest.raises(ValueError):
        parse_api_keys("cle:ali:admin")
