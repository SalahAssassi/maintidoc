"""Extraction des PDF MaintiDoc vers des fichiers JSON structurés."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pymupdf
from langdetect import DetectorFactory, LangDetectException, detect

from ingestion.cleaning import clean_text, find_repeated_lines
from ingestion.incidents import IncidentTableReader


DetectorFactory.seed = 0

ROOT = Path(__file__).resolve().parents[1]
CORPUS_CSV = ROOT / "corpus" / "corpus.csv"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

SUPPORTED_LANGUAGES = {"fr", "en"}


def load_corpus() -> list[dict[str, str]]:
    """Charge le fichier corpus.csv."""
    with CORPUS_CSV.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)
        return list(reader)


def find_document(doc_id: str) -> dict[str, str]:
    """Retourne la ligne du corpus correspondant à doc_id."""
    for row in load_corpus():
        if row["doc_id"] == doc_id:
            return row

    raise ValueError(
        f"Document introuvable dans corpus.csv : {doc_id}"
    )


def detect_language(text: str) -> str:
    """
    Détecte la langue d'un texte.

    Retourne 'unknown' si le texte est trop court ou si
    langdetect ne parvient pas à déterminer la langue.
    """
    sample = text.strip()

    if len(sample) < 50:
        return "unknown"

    try:
        return detect(sample)
    except LangDetectException:
        return "unknown"


def table_to_markdown(table_data: list[list[object]]) -> str:
    """
    Convertit un tableau extrait par PyMuPDF en Markdown simple.
    """
    if not table_data:
        return ""

    rows: list[list[str]] = []

    for row in table_data:
        cleaned_row = [
            clean_text("" if cell is None else str(cell))
            for cell in row
        ]
        rows.append(cleaned_row)

    if not rows:
        return ""

    column_count = max(len(row) for row in rows)

    for row in rows:
        while len(row) < column_count:
            row.append("")

    header = rows[0]
    separator = ["---"] * column_count

    markdown_lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]

    for row in rows[1:]:
        markdown_lines.append(
            "| " + " | ".join(row) + " |"
        )

    return "\n".join(markdown_lines)


def extract_tables(page: pymupdf.Page) -> list[str]:
    """
    Extrait les tableaux d'une page et les convertit en Markdown.

    Si PyMuPDF ne détecte aucun tableau, retourne une liste vide.
    """
    tables_markdown: list[str] = []

    try:
        tables = page.find_tables()

        for table in tables.tables:
            data = table.extract()
            markdown = table_to_markdown(data)

            if markdown:
                tables_markdown.append(markdown)

    except Exception as exc:
        print(
            f"  AVERTISSEMENT : extraction tableau impossible "
            f"page {page.number + 1} : {exc}"
        )

    return tables_markdown


def extract_raw_pages(
    document: pymupdf.Document,
) -> list[str]:
    """
    Extrait d'abord le texte brut de toutes les pages.

    Ce premier passage est nécessaire pour identifier les
    en-têtes et pieds de page répétés.
    """
    pages_text: list[str] = []

    for page in document:
        text = page.get_text("text")
        pages_text.append(text)

    return pages_text


def extract_document(doc_id: str) -> Path:
    """
    Extrait un document du corpus vers data/processed/<doc_id>.json.
    """
    metadata = find_document(doc_id)

    pdf_path = RAW_DIR / metadata["fichier"]

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF introuvable : {pdf_path}"
        )

    print(f"\n=== Extraction {doc_id} ===")
    print(f"PDF : {pdf_path}")
    print(f"Titre : {metadata['titre']}")

    document = pymupdf.open(pdf_path)

    try:
        raw_pages = extract_raw_pages(document)

        repeated_lines = find_repeated_lines(
            raw_pages,
            threshold=0.50,
        )

        pages = []

        kept_fr = 0
        kept_en = 0
        ignored_language = 0
        unknown_language = 0
        total_tables = 0
        total_incidents = 0

        # Lit les tableaux d'incidents en matrice (lettres + croix).
        # Un seul lecteur par document : la légende peut être sur une
        # page et le tableau se poursuivre sur la suivante.
        incident_reader = IncidentTableReader()

        for page_index, page in enumerate(document):
            page_number = page_index + 1

            raw_text = raw_pages[page_index]

            cleaned_text = clean_text(
                raw_text,
                repeated_lines=repeated_lines,
            )

            language = detect_language(cleaned_text)

            tables = extract_tables(page)
            total_tables += len(tables)

            incidents = incident_reader.read_page(page)
            total_incidents += len(incidents)

            if not cleaned_text and not tables:
                print(
                    f"  Page {page_number:>3} vide après nettoyage"
                )
                continue

            keep_page = (
                language in SUPPORTED_LANGUAGES
                or language == "unknown"
            )

            if not keep_page:
                ignored_language += 1

                print(
                    f"  Page {page_number:>3} ignorée "
                    f"(langue={language})"
                )
                continue

            if language == "fr":
                kept_fr += 1
            elif language == "en":
                kept_en += 1
            else:
                unknown_language += 1

            pages.append(
                {
                    "page": page_number,
                    "langue": language,
                    "texte": cleaned_text,
                    "tableaux": tables,
                    "incidents": incidents,
                }
            )

        result = {
            "document": {
                "doc_id": metadata["doc_id"],
                "titre": metadata["titre"],
                "famille": metadata["famille"],
                "equipement": metadata["equipement"],
                "version": metadata["version"],
                "langue_corpus": metadata["langue"],
                "source": metadata["source"],
                "licence": metadata["licence"],
                "niveau_acces": metadata["niveau_acces"],
                "fichier": metadata["fichier"],
            },
            "stats": {
                "pages_pdf": len(document),
                "pages_gardees": len(pages),
                "pages_fr": kept_fr,
                "pages_en": kept_en,
                "pages_langue_inconnue": unknown_language,
                "pages_langue_ignoree": ignored_language,
                "lignes_repetitives_detectees": len(
                    repeated_lines
                ),
                "tableaux": total_tables,
                "lignes_incidents": total_incidents,
            },
            "pages": pages,
        }

        PROCESSED_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = PROCESSED_DIR / f"{doc_id}.json"

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=2,
            )

        print()
        print(f"Extraction terminée : {output_path}")
        print(
            f"Pages : {len(pages)}/{len(document)} "
            f"| FR={kept_fr} "
            f"| EN={kept_en} "
            f"| unknown={unknown_language} "
            f"| ignorées={ignored_language}"
        )
        print(
            f"Tableaux détectés : {total_tables}"
        )
        print(
            f"Lignes d'incidents reconstruites : {total_incidents}"
        )
        print(
            "Lignes répétitives détectées : "
            f"{len(repeated_lines)}"
        )

        return output_path

    finally:
        document.close()


def extract_all() -> None:
    """Extrait tous les documents déclarés dans corpus.csv."""
    rows = load_corpus()

    success = 0
    errors = 0

    for row in rows:
        doc_id = row["doc_id"]

        try:
            extract_document(doc_id)
            success += 1

        except Exception as exc:
            errors += 1
            print(
                f"\nERREUR {doc_id} : {exc}"
            )

    print()
    print("=" * 60)
    print(
        f"Extraction globale terminée : "
        f"{success} succès, {errors} erreur(s)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extraction des PDF MaintiDoc"
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--doc-id",
        help="Extraire un seul document, ex. P008",
    )

    group.add_argument(
        "--all",
        action="store_true",
        help="Extraire tout le corpus",
    )

    args = parser.parse_args()

    if args.doc_id:
        extract_document(args.doc_id)
    else:
        extract_all()


if __name__ == "__main__":
    main()