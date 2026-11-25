"""Accès PostgreSQL/pgvector pour les chunks MaintiDoc."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from config import settings


ROLE_LEVELS = {
    "public": 0,
    "technicien": 1,
    "chef_equipe": 2,
}


def allowed_levels(role: str) -> list[str]:
    """Niveaux d'accès lisibles par un rôle (ex. technicien -> public + technicien)."""
    if role not in ROLE_LEVELS:
        raise ValueError(f"Rôle inconnu : {role}")
    return [name for name, level in ROLE_LEVELS.items() if level <= ROLE_LEVELS[role]]


@dataclass
class SearchResult:
    """Résultat d'une recherche vectorielle."""

    id: str
    doc_id: str
    page: int
    section: str | None
    chunk_type: str
    niveau_acces: str
    langue: str | None
    famille: str | None
    equipement: str | None
    content: str
    content_hash: str
    distance: float


class VectorStore:
    """Couche d'accès à PostgreSQL + pgvector."""

    def __init__(self) -> None:
        self.dsn = settings.postgres_dsn

    def connect(self) -> psycopg.Connection:
        """Ouvre une connexion et active le type vector."""
        conn = psycopg.connect(self.dsn)
        register_vector(conn)
        return conn

    def upsert_document(
        self,
        document: dict[str, Any],
    ) -> None:
        """Insère ou met à jour les métadonnées d'un document."""
        sql = """
        INSERT INTO documents (
            doc_id,
            titre,
            famille,
            equipement,
            version,
            langue,
            source,
            licence,
            niveau_acces,
            fichier,
            sha256,
            pages
        )
        VALUES (
            %(doc_id)s,
            %(titre)s,
            %(famille)s,
            %(equipement)s,
            %(version)s,
            %(langue)s,
            %(source)s,
            %(licence)s,
            %(niveau_acces)s,
            %(fichier)s,
            %(sha256)s,
            %(pages)s
        )
        ON CONFLICT (doc_id)
        DO UPDATE SET
            titre = EXCLUDED.titre,
            famille = EXCLUDED.famille,
            equipement = EXCLUDED.equipement,
            version = EXCLUDED.version,
            langue = EXCLUDED.langue,
            source = EXCLUDED.source,
            licence = EXCLUDED.licence,
            niveau_acces = EXCLUDED.niveau_acces,
            fichier = EXCLUDED.fichier,
            sha256 = EXCLUDED.sha256,
            pages = EXCLUDED.pages,
            updated_at = NOW()
        """

        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, document)

    def upsert(
        self,
        chunk: dict[str, Any],
        embedding: list[float],
    ) -> None:
        """
        Insère un chunk.

        content_hash est UNIQUE : une ré-indexation du même contenu
        ne crée donc pas de doublon.
        """
        sql = """
        INSERT INTO chunks (
            id,
            doc_id,
            page,
            section,
            chunk_type,
            niveau_acces,
            langue,
            famille,
            equipement,
            version,
            content,
            content_hash,
            embedding
        )
        VALUES (
            %(id)s,
            %(doc_id)s,
            %(page)s,
            %(section)s,
            %(chunk_type)s,
            %(niveau_acces)s,
            %(langue)s,
            %(famille)s,
            %(equipement)s,
            %(version)s,
            %(content)s,
            %(content_hash)s,
            %(embedding)s
        )
        ON CONFLICT (content_hash)
        DO UPDATE SET
            id = EXCLUDED.id,
            doc_id = EXCLUDED.doc_id,
            page = EXCLUDED.page,
            section = EXCLUDED.section,
            chunk_type = EXCLUDED.chunk_type,
            niveau_acces = EXCLUDED.niveau_acces,
            langue = EXCLUDED.langue,
            famille = EXCLUDED.famille,
            equipement = EXCLUDED.equipement,
            version = EXCLUDED.version,
            content = EXCLUDED.content,
            embedding = EXCLUDED.embedding
        """

        params = {
            "id": chunk["id"],
            "doc_id": chunk["doc_id"],
            "page": chunk["page"],
            "section": chunk.get("section"),
            "chunk_type": chunk["chunk_type"],
            "niveau_acces": chunk["niveau_acces"],
            "langue": chunk.get("langue"),
            "famille": chunk.get("famille"),
            "equipement": chunk.get("equipement"),
            "version": chunk.get("version"),
            "content": chunk["content"],
            "content_hash": chunk["content_hash"],
            "embedding": embedding,
        }

        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)

    def search(
        self,
        embedding: list[float],
        role: str,
        limit: int = 5,
        doc_id: str | None = None,
    ) -> list[SearchResult]:
        """
        Recherche les chunks les plus proches de l'embedding.

        - filtre les chunks selon le rôle de l'utilisateur ;
        - limite éventuellement la recherche à un seul document (doc_id).
        """
        if role not in ROLE_LEVELS:
            raise ValueError(f"Rôle inconnu : {role}")
        if limit < 1:
            raise ValueError("limit doit être supérieur à 0.")

        allowed_roles = [
            name
            for name, level in ROLE_LEVELS.items()
            if level <= ROLE_LEVELS[role]
        ]

        # pgvector attend un vecteur numpy float32 : une liste Python
        # serait envoyée comme double precision[] et <=> échouerait.
        query_vector = np.asarray(embedding, dtype=np.float32)

        sql = """
        SELECT
            id,
            doc_id,
            page,
            section,
            chunk_type,
            niveau_acces,
            langue,
            famille,
            equipement,
            content,
            content_hash,
            embedding <=> %(embedding)s AS distance
        FROM chunks
        WHERE niveau_acces = ANY(%(allowed_roles)s)
          AND (%(doc_id)s::text IS NULL OR doc_id = %(doc_id)s)
        ORDER BY embedding <=> %(embedding)s
        LIMIT %(limit)s
        """

        params = {
            "embedding": query_vector,
            "allowed_roles": allowed_roles,
            "doc_id": doc_id,
            "limit": limit,
        }

        with self.connect() as conn:
            register_vector(conn)
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()

        return [
            SearchResult(
                id=row[0],
                doc_id=row[1],
                page=row[2],
                section=row[3],
                chunk_type=row[4],
                niveau_acces=row[5],
                langue=row[6],
                famille=row[7],
                equipement=row[8],
                content=row[9],
                content_hash=row[10],
                distance=float(row[11]),
            )
            for row in rows
        ]

    def delete_document_chunks(self, doc_id: str) -> int:
        """
        Supprime tous les chunks d'un document avant sa ré-indexation.

        Sans cette étape, des chunks devenus obsolètes (ancien découpage)
        resteraient en base, car l'upsert ne remplace que les contenus
        identiques (même content_hash).
        """
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM chunks WHERE doc_id = %s",
                    (doc_id,),
                )
                return cur.rowcount

    def list_documents(self, role: str) -> list[dict[str, Any]]:
        """Documents dont le niveau d'accès est autorisé pour ce rôle."""
        sql = """
        SELECT doc_id, titre, famille, equipement, langue, niveau_acces, pages
        FROM documents
        WHERE niveau_acces = ANY(%(levels)s)
        ORDER BY doc_id
        """
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, {"levels": allowed_levels(role)})
                columns = [c.name for c in cur.description]
                return [dict(zip(columns, row)) for row in cur.fetchall()]

    def ping(self) -> bool:
        """Vérifie que PostgreSQL répond."""
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone() == (1,)

    def count_chunks(self) -> int:
        """Retourne le nombre total de chunks indexés."""
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM chunks"
                )
                row = cur.fetchone()

        return int(row[0]) if row else 0