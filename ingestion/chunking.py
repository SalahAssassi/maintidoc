"""Découpage des documents MaintiDoc en chunks LlamaIndex."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode


ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
CHUNKS_DIR = PROCESSED_DIR / "chunks"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60

# À partir de ce nombre de lignes d'incidents reconstruites, la page est
# traitée comme une page de dépannage : ses chunks "text" et "table" bruts
# (croix sans alignement) sont remplacés par des chunks "incident" explicites.
MIN_INCIDENT_ROWS = 3


def content_hash(text: str) -> str:
    """Calcule une empreinte SHA-256 stable du contenu."""
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def infer_section(text: str) -> str:
    """
    Tente d'identifier la section d'une page.

    On utilise la première ligne suffisamment informative.
    """
    if not text:
        return "section_inconnue"

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    for line in lines[:10]:
        if len(line) > 120:
            continue

        if re.fullmatch(
            r"\d+\s*/\s*\d+",
            line,
        ):
            continue

        if re.fullmatch(
            r"\d+",
            line,
        ):
            continue

        return line

    return "section_inconnue"


def is_table_of_contents(section: str) -> bool:
    """
    Détecte les pages de sommaire ou table des matières.

    Cela évite de transformer un sommaire détecté par PyMuPDF
    en faux chunk de type tableau.
    """
    normalized = section.strip().lower()

    toc_titles = {
        "sommaire",
        "table des matières",
        "table des matieres",
        "contents",
        "table of contents",
    }

    return normalized in toc_titles


def load_processed_document(
    doc_id: str,
) -> dict:
    """
    Charge data/processed/<doc_id>.json.
    """
    path = PROCESSED_DIR / f"{doc_id}.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Document traité introuvable : {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def build_metadata(
    document: dict,
    page: dict,
    section: str,
    chunk_type: str,
) -> dict:
    """
    Construit les métadonnées communes à un chunk.
    """
    return {
        "doc_id": document["doc_id"],
        "page": page["page"],
        "section": section,
        "famille": document["famille"],
        "equipement": document["equipement"],
        "version": document["version"],
        "langue": page["langue"],
        "niveau_acces": document["niveau_acces"],
        "chunk_type": chunk_type,
    }


def make_text_nodes(
    document: dict,
    page: dict,
    splitter: SentenceSplitter,
) -> list[TextNode]:
    """
    Découpe le texte d'une page en plusieurs TextNode.
    """
    text = page.get("texte", "").strip()

    if not text:
        return []

    section = infer_section(text)

    chunks = splitter.split_text(text)

    nodes: list[TextNode] = []

    for index, chunk in enumerate(chunks):
        chunk = chunk.strip()

        if not chunk:
            continue

        metadata = build_metadata(
            document=document,
            page=page,
            section=section,
            chunk_type="text",
        )

        digest = content_hash(chunk)

        metadata["content_hash"] = digest
        metadata["chunk_index"] = index

        node_id = (
            f"{document['doc_id']}"
            f"-p{page['page']}"
            f"-text-{index}"
            f"-{digest[:12]}"
        )

        node = TextNode(
            id_=node_id,
            text=chunk,
            metadata=metadata,
        )

        nodes.append(node)

    return nodes


def make_table_nodes(
    document: dict,
    page: dict,
) -> list[TextNode]:
    """
    Transforme chaque tableau en un TextNode entier.

    Contrairement au texte, un tableau n'est jamais découpé.

    Les pages de sommaire sont exclues afin d'éviter
    les faux tableaux détectés automatiquement par PyMuPDF.
    """
    tables = page.get("tableaux", [])

    if not tables:
        return []

    section = infer_section(
        page.get("texte", "")
    )

    if is_table_of_contents(section):
        return []

    nodes: list[TextNode] = []

    for index, table in enumerate(tables):
        table = table.strip()

        if not table:
            continue

        metadata = build_metadata(
            document=document,
            page=page,
            section=section,
            chunk_type="table",
        )

        digest = content_hash(table)

        metadata["content_hash"] = digest
        metadata["chunk_index"] = index

        node_id = (
            f"{document['doc_id']}"
            f"-p{page['page']}"
            f"-table-{index}"
            f"-{digest[:12]}"
        )

        node = TextNode(
            id_=node_id,
            text=table,
            metadata=metadata,
        )

        nodes.append(node)

    return nodes


def make_incident_nodes(
    document: dict,
    page: dict,
) -> list[TextNode]:
    """
    Crée un chunk par symptôme du tableau d'incidents de la page.

    Chaque chunk liste toutes les causes possibles de ce symptôme avec
    leur remède, sous une forme explicite que le LLM n'a pas à interpréter.
    """
    incidents = page.get("incidents", [])

    if len(incidents) < MIN_INCIDENT_ROWS:
        return []

    by_symptom: dict[str, list[dict]] = {}

    for row in incidents:
        for symptom in row["symptomes"] or ["Symptôme non précisé"]:
            by_symptom.setdefault(symptom, []).append(row)

    section = infer_section(page.get("texte", ""))
    nodes: list[TextNode] = []

    for index, (symptom, rows) in enumerate(by_symptom.items()):
        # En-tête volontairement court : le nom du document et de l'équipement
        # sont dans les métadonnées. Les répéter ici rendait ces chunks proches
        # de TOUTE question citant l'équipement (ex. une question de stockage).
        lines = [
            f"Dépannage - Symptôme : {symptom}",
            "Causes possibles et remèdes :",
        ]

        for row in rows:
            lines.append(f"- Cause : {row['cause']}")
            lines.append(f"  Remède : {row['remede'] or 'non précisé'}")

        text = "\n".join(lines)

        metadata = build_metadata(
            document=document,
            page=page,
            section=section,
            chunk_type="incident",
        )

        digest = content_hash(text)

        metadata["content_hash"] = digest
        metadata["chunk_index"] = index

        node_id = (
            f"{document['doc_id']}"
            f"-p{page['page']}"
            f"-incident-{index}"
            f"-{digest[:12]}"
        )

        nodes.append(
            TextNode(
                id_=node_id,
                text=text,
                metadata=metadata,
            )
        )

    return nodes


def serialize_node(
    node: TextNode,
) -> dict:
    """
    Convertit un TextNode en dictionnaire JSON simple.
    """
    return {
        "id": node.node_id,
        "text": node.text,
        "metadata": node.metadata,
    }


def chunk_document(
    doc_id: str,
) -> Path:
    """
    Transforme un document traité en fichier JSONL de chunks.
    """
    data = load_processed_document(doc_id)

    document = data["document"]
    pages = data["pages"]

    splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    all_nodes: list[TextNode] = []

    text_nodes_count = 0
    table_nodes_count = 0
    incident_nodes_count = 0

    print()
    print(f"=== Chunking {doc_id} ===")
    print(f"Titre : {document['titre']}")
    print(
        f"Paramètres : "
        f"chunk_size={CHUNK_SIZE}, "
        f"overlap={CHUNK_OVERLAP}"
    )

    for page in pages:
        incident_nodes = make_incident_nodes(
            document=document,
            page=page,
        )

        if incident_nodes:
            # Page de dépannage : les chunks incident remplacent le texte
            # et le tableau bruts, dont l'ordre de lecture est faux.
            incident_nodes_count += len(incident_nodes)
            all_nodes.extend(incident_nodes)
            continue

        text_nodes = make_text_nodes(
            document=document,
            page=page,
            splitter=splitter,
        )

        table_nodes = make_table_nodes(
            document=document,
            page=page,
        )

        text_nodes_count += len(text_nodes)
        table_nodes_count += len(table_nodes)

        all_nodes.extend(text_nodes)
        all_nodes.extend(table_nodes)

    CHUNKS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        CHUNKS_DIR / f"{doc_id}.jsonl"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for node in all_nodes:
            line = json.dumps(
                serialize_node(node),
                ensure_ascii=False,
            )

            file.write(line + "\n")

    print(
        f"Pages traitées : {len(pages)}"
    )

    print(
        f"Chunks texte : {text_nodes_count}"
    )

    print(
        f"Chunks tableaux : {table_nodes_count}"
    )

    print(
        f"Chunks incidents : {incident_nodes_count}"
    )

    print(
        f"Chunks total : {len(all_nodes)}"
    )

    print(
        f"Sortie : {output_path}"
    )

    return output_path


def list_processed_documents() -> list[str]:
    """
    Retourne les doc_id disponibles dans data/processed.
    """
    documents = []

    for path in sorted(
        PROCESSED_DIR.glob("*.json")
    ):
        documents.append(
            path.stem
        )

    return documents


def chunk_all() -> None:
    """
    Découpe tous les documents déjà extraits.
    """
    doc_ids = list_processed_documents()

    success = 0
    errors = 0
    total_chunks = 0

    for doc_id in doc_ids:
        try:
            output_path = chunk_document(
                doc_id
            )

            with output_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                chunk_count = sum(
                    1 for _ in file
                )

            total_chunks += chunk_count
            success += 1

        except Exception as exc:
            errors += 1

            print(
                f"\nERREUR {doc_id} : {exc}"
            )

    print()
    print("=" * 60)
    print(
        f"Chunking global terminé : "
        f"{success} succès, "
        f"{errors} erreur(s), "
        f"{total_chunks} chunks"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Découpage des documents MaintiDoc"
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
            "Découper un seul document, "
            "ex. P008"
        ),
    )

    group.add_argument(
        "--all",
        action="store_true",
        help="Découper tous les documents",
    )

    args = parser.parse_args()

    if args.doc_id:
        chunk_document(
            args.doc_id
        )
    else:
        chunk_all()


if __name__ == "__main__":
    main()