"""Indexation des chunks MaintiDoc dans PostgreSQL + pgvector."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from langchain_ollama import OllamaEmbeddings

from config import settings
from retrieval.vector_store import VectorStore


ROOT = Path(__file__).resolve().parents[1]

CORPUS_CSV = ROOT / "corpus" / "corpus.csv"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CHUNKS_DIR = PROCESSED_DIR / "chunks"

DEFAULT_BATCH_SIZE = 16


def load_corpus() -> list[dict[str, str]]:
    """Charge corpus/corpus.csv."""
    with CORPUS_CSV.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


def find_corpus_document(
    doc_id: str,
) -> dict[str, str]:
    """Retourne les métadonnées corpus d'un document."""
    for row in load_corpus():
        if row["doc_id"] == doc_id:
            return row

    raise ValueError(
        f"Document introuvable dans corpus.csv : {doc_id}"
    )


def sha256_file(path: Path) -> str:
    """Calcule le SHA-256 d'un fichier."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def load_processed_document(
    doc_id: str,
) -> dict[str, Any]:
    """Charge le JSON généré pendant T1.1."""
    path = PROCESSED_DIR / f"{doc_id}.json"

    if not path.exists():
        raise FileNotFoundError(
            f"JSON traité introuvable : {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def load_chunks(
    doc_id: str,
) -> list[dict[str, Any]]:
    """Charge les chunks JSONL générés pendant T1.2."""
    path = CHUNKS_DIR / f"{doc_id}.jsonl"

    if not path.exists():
        raise FileNotFoundError(
            f"Chunks introuvables : {path}"
        )

    chunks: list[dict[str, Any]] = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                chunks.append(
                    json.loads(line)
                )

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"JSON invalide dans {path}, "
                    f"ligne {line_number}"
                ) from exc

    return chunks


def prepare_document_metadata(
    doc_id: str,
) -> dict[str, Any]:
    """
    Prépare les métadonnées à insérer
    dans la table documents.
    """
    corpus = find_corpus_document(doc_id)
    processed = load_processed_document(doc_id)

    pdf_path = RAW_DIR / corpus["fichier"]

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF introuvable : {pdf_path}"
        )

    return {
        "doc_id": corpus["doc_id"],
        "titre": corpus["titre"],
        "famille": corpus["famille"],
        "equipement": corpus["equipement"],
        "version": corpus["version"],
        "langue": corpus["langue"],
        "source": corpus["source"],
        "licence": corpus["licence"],
        "niveau_acces": corpus["niveau_acces"],
        "fichier": corpus["fichier"],
        "sha256": sha256_file(pdf_path),
        "pages": processed["stats"]["pages_pdf"],
    }


def prepare_chunk(
    raw_chunk: dict[str, Any],
) -> dict[str, Any]:
    """
    Transforme un chunk JSONL dans le format
    attendu par VectorStore.upsert().
    """
    metadata = raw_chunk["metadata"]

    return {
        "id": raw_chunk["id"],
        "doc_id": metadata["doc_id"],
        "page": metadata["page"],
        "section": metadata.get("section"),
        "chunk_type": metadata["chunk_type"],
        "niveau_acces": metadata["niveau_acces"],
        "langue": metadata.get("langue"),
        "famille": metadata.get("famille"),
        "equipement": metadata.get("equipement"),
        "version": metadata.get("version"),
        "content": raw_chunk["text"],
        "content_hash": metadata["content_hash"],
    }


def make_embedder() -> OllamaEmbeddings:
    """Construit le client BGE-M3 via Ollama."""
    return OllamaEmbeddings(
        model=settings.embed_model,
        base_url=settings.ollama_base_url,
    )


def validate_embedding(
    embedding: list[float],
) -> None:
    """Vérifie la dimension de l'embedding."""
    if len(embedding) != settings.embed_dim:
        raise ValueError(
            "Dimension embedding incorrecte : "
            f"{len(embedding)} obtenue, "
            f"{settings.embed_dim} attendue"
        )


def index_document(
    doc_id: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """
    Indexe un document complet.

    Les embeddings sont calculés par lots afin
    de réduire les appels à Ollama.
    """
    start_time = time.perf_counter()

    print()
    print("=" * 60)
    print(f"Indexation : {doc_id}")

    document = prepare_document_metadata(doc_id)
    raw_chunks = load_chunks(doc_id)

    if not raw_chunks:
        print("Aucun chunk à indexer.")
        return 0

    print(f"Titre : {document['titre']}")
    print(f"Chunks à indexer : {len(raw_chunks)}")
    print(f"Modèle embedding : {settings.embed_model}")
    print(f"Dimension attendue : {settings.embed_dim}")
    print(f"Taille des lots : {batch_size}")

    store = VectorStore()
    embedder = make_embedder()

    # Étape 1 : document
    store.upsert_document(document)

    # Étape 1 bis : on repart d'une base propre pour ce document
    deleted = store.delete_document_chunks(doc_id)
    print(f"Anciens chunks supprimés : {deleted}")

    indexed = 0

    # Étape 2 : chunks par lots
    for start in range(
        0,
        len(raw_chunks),
        batch_size,
    ):
        batch = raw_chunks[
            start : start + batch_size
        ]

        texts = [
            chunk["text"]
            for chunk in batch
        ]

        batch_number = (
            start // batch_size
        ) + 1

        total_batches = (
            len(raw_chunks)
            + batch_size
            - 1
        ) // batch_size

        print(
            f"  Lot {batch_number}/{total_batches} "
            f"({len(batch)} chunks)..."
        )

        embeddings = embedder.embed_documents(
            texts
        )

        if len(embeddings) != len(batch):
            raise RuntimeError(
                "Ollama n'a pas retourné le même "
                "nombre d'embeddings que de chunks."
            )

        for raw_chunk, embedding in zip(
            batch,
            embeddings,
            strict=True,
        ):
            validate_embedding(embedding)

            chunk = prepare_chunk(
                raw_chunk
            )

            store.upsert(
                chunk=chunk,
                embedding=embedding,
            )

            indexed += 1

    elapsed = time.perf_counter() - start_time

    print()
    print(f"Document indexé : {doc_id}")
    print(f"Chunks traités : {indexed}")
    print(
        f"Chunks actuellement en base : "
        f"{store.count_chunks()}"
    )
    print(
        f"Durée : {elapsed:.1f} s"
    )

    return indexed


def list_chunk_documents() -> list[str]:
    """Retourne les documents disponibles pour indexation."""
    return [
        path.stem
        for path in sorted(
            CHUNKS_DIR.glob("*.jsonl")
        )
    ]


def index_all(
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> None:
    """Indexe tous les documents disponibles."""
    doc_ids = list_chunk_documents()

    if not doc_ids:
        raise RuntimeError(
            f"Aucun fichier JSONL trouvé dans {CHUNKS_DIR}"
        )

    global_start = time.perf_counter()

    success = 0
    errors = 0
    indexed_chunks = 0

    for doc_id in doc_ids:
        try:
            count = index_document(
                doc_id,
                batch_size=batch_size,
            )

            indexed_chunks += count
            success += 1

        except Exception as exc:
            errors += 1

            print()
            print(
                f"ERREUR {doc_id} : "
                f"{type(exc).__name__}: {exc}"
            )

    elapsed = (
        time.perf_counter()
        - global_start
    )

    store = VectorStore()

    print()
    print("=" * 60)
    print("INDEXATION GLOBALE TERMINÉE")
    print(f"Documents réussis : {success}")
    print(f"Documents en erreur : {errors}")
    print(
        f"Chunks traités pendant cette exécution : "
        f"{indexed_chunks}"
    )
    print(
        f"Chunks présents dans PostgreSQL : "
        f"{store.count_chunks()}"
    )
    print(
        f"Durée totale : {elapsed:.1f} s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Indexation MaintiDoc dans "
            "PostgreSQL + pgvector"
        )
    )

    group = (
        parser.add_mutually_exclusive_group(
            required=True
        )
    )

    group.add_argument(
        "--doc-id",
        help=(
            "Indexer un document, "
            "par exemple P008"
        ),
    )

    group.add_argument(
        "--all",
        action="store_true",
        help="Indexer tous les documents",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=(
            "Nombre de chunks envoyés à Ollama "
            "par lot (défaut : 16)"
        ),
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error(
            "--batch-size doit être supérieur à 0"
        )

    if args.doc_id:
        index_document(
            args.doc_id,
            batch_size=args.batch_size,
        )
    else:
        index_all(
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()