"""API FastAPI de MaintiDoc (T1.4).

Lancement :
    uv run uvicorn api.main:app --reload --port 8000

Documentation interactive : http://localhost:8000/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, status

from api.auth import User, get_current_user, get_users
from api.schemas import AskRequest, AskResponse, DocumentOut, HealthOut, SourceOut
from config import settings
from rag.service import RAGService
from retrieval.vector_store import VectorStore

logger = logging.getLogger("maintidoc.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")

EXCERPT_LENGTH = 300


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Au démarrage : vérifie les clés d'API et charge le service RAG une seule fois."""
    users = get_users()  # lève une erreur claire si API_KEYS est mal formé
    if not users:
        logger.warning("Aucune clé d'API configurée (API_KEYS vide) : toutes les requêtes seront refusées.")
    app.state.store = VectorStore()
    app.state.rag = RAGService()
    logger.info("MaintiDoc API prête : %d utilisateur(s) configuré(s).", len(users))
    yield


app = FastAPI(
    title="MaintiDoc API",
    description=(
        "Assistant documentaire de maintenance. Réponses fondées sur la documentation, "
        "avec références vérifiables. Le système ne pilote aucun équipement."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def get_store(request: Request) -> VectorStore:
    return request.app.state.store


def get_rag(request: Request) -> RAGService:
    return request.app.state.rag


@app.get("/health", response_model=HealthOut, tags=["Système"])
def health(store: VectorStore = Depends(get_store)) -> HealthOut:
    """État de PostgreSQL et d'Ollama (sans authentification)."""
    try:
        database = "ok" if store.ping() else "erreur"
    except Exception:  # noqa: BLE001 - on veut un état, pas une trace
        database = "injoignable"

    models = {settings.embed_model: False, settings.llm_model: False}
    try:
        response = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=3)
        response.raise_for_status()
        available = {m["name"] for m in response.json().get("models", [])}
        models = {name: any(a == name or a.startswith(f"{name}:") for a in available) for name in models}
        ollama = "ok"
    except Exception:  # noqa: BLE001
        ollama = "injoignable"

    healthy = database == "ok" and ollama == "ok" and all(models.values())
    return HealthOut(status="ok" if healthy else "degrade", database=database, ollama=ollama, models=models)


@app.get("/documents", response_model=list[DocumentOut], tags=["Documents"])
def list_documents(
    user: User = Depends(get_current_user),
    store: VectorStore = Depends(get_store),
) -> list[DocumentOut]:
    """Documents que l'utilisateur a le droit de consulter."""
    return [DocumentOut(**row) for row in store.list_documents(user.role)]


@app.post("/ask", response_model=AskResponse, tags=["Questions"])
def ask(
    payload: AskRequest,
    user: User = Depends(get_current_user),
    rag: RAGService = Depends(get_rag),
) -> AskResponse:
    """Pose une question. Le rôle utilisé pour filtrer les sources est celui de la clé d'API."""
    try:
        result = rag.answer(
            question=payload.question,
            role=user.role,  # jamais une valeur fournie par le client
            top_k=payload.top_k,
            doc_id=payload.doc_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    # Journalisation minimale : qui, quel mode, combien de temps. Pas le contenu de la question.
    logger.info(
        "ask user=%s role=%s mode=%s sources=%d duree=%.1fs",
        user.name, user.role, result.mode, len(result.sources), result.duration_s,
    )

    return AskResponse(
        question=result.question,
        answer=result.answer,
        mode=result.mode,
        citations=result.citations,
        invalid_citations=result.invalid_citations,
        repaired_citations=result.repaired_citations,
        selection=result.selection,
        sources=[
            SourceOut(
                reference=f"[{s.doc_id}, p.{s.page}]",
                doc_id=s.doc_id,
                page=s.page,
                section=s.section,
                chunk_type=s.chunk_type,
                niveau_acces=s.niveau_acces,
                distance=round(s.distance, 4),
                extrait=s.content[:EXCERPT_LENGTH],
            )
            for s in result.sources
        ],
        duration_s=round(result.duration_s, 2),
        user=user.name,
        role=user.role,
    )
