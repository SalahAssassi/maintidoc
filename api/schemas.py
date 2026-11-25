"""Schémas Pydantic des requêtes et réponses de l'API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Question posée à MaintiDoc."""

    question: str = Field(..., min_length=3, max_length=1000, examples=["Le palier de ma pompe chauffe, que faire ?"])
    top_k: int = Field(5, ge=1, le=10, description="Nombre de passages récupérés")
    doc_id: str | None = Field(
        None,
        pattern=r"^[A-Z]\d{3}$",
        description="Limiter la recherche à un document (ex. P008)",
    )


class SourceOut(BaseModel):
    """Passage documentaire utilisé pour répondre."""

    reference: str
    doc_id: str
    page: int
    section: str | None
    chunk_type: str
    niveau_acces: str
    distance: float
    extrait: str


class AskResponse(BaseModel):
    """Réponse de MaintiDoc, avec traçabilité complète."""

    question: str
    answer: str
    mode: str
    citations: list[str]
    invalid_citations: list[str]
    repaired_citations: list[str]
    selection: str | None
    sources: list[SourceOut]
    duration_s: float
    user: str
    role: str


class DocumentOut(BaseModel):
    """Document du corpus visible par l'utilisateur."""

    doc_id: str
    titre: str
    famille: str | None
    equipement: str | None
    langue: str | None
    niveau_acces: str
    pages: int | None


class HealthOut(BaseModel):
    """État des dépendances de l'API."""

    status: str
    database: str
    ollama: str
    models: dict[str, bool]
