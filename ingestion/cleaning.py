"""Fonctions de nettoyage du texte extrait des documents MaintiDoc."""

from __future__ import annotations

import re
from collections import Counter


def normalize_whitespace(text: str) -> str:
    """
    Normalise les espaces tout en conservant les retours à la ligne.

    Exemple :
        "Pompe    centrifuge" -> "Pompe centrifuge"
    """
    lines = []

    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line)
        line = line.strip()

        if line:
            lines.append(line)

    return "\n".join(lines)


def normalize_line(line: str) -> str:
    """
    Normalise une ligne pour permettre la détection des lignes répétées.

    On :
    - met en minuscules ;
    - supprime les espaces multiples ;
    - retire les numéros seuls susceptibles d'être des numéros de page.
    """
    line = line.strip().lower()
    line = re.sub(r"\s+", " ", line)

    if re.fullmatch(r"\d+", line):
        return ""

    return line


def find_repeated_lines(
    pages_text: list[str],
    threshold: float = 0.50,
) -> set[str]:
    """
    Identifie les lignes répétées sur une grande partie des pages.

    Une ligne présente sur plus de `threshold` des pages est considérée
    comme un en-tête ou un pied de page potentiel.

    Exemple :
        "NOTICE D'UTILISATION"
        présent sur 35 pages sur 44
        -> considéré comme répétitif.
    """
    if not pages_text:
        return set()

    occurrences: Counter[str] = Counter()

    for text in pages_text:
        unique_lines = set()

        for line in text.splitlines():
            normalized = normalize_line(line)

            if len(normalized) >= 4:
                unique_lines.add(normalized)

        occurrences.update(unique_lines)

    minimum_pages = max(2, int(len(pages_text) * threshold))

    return {
        line
        for line, count in occurrences.items()
        if count >= minimum_pages
    }


def remove_repeated_lines(
    text: str,
    repeated_lines: set[str],
) -> str:
    """
    Supprime du texte les lignes identifiées comme répétitives.
    """
    cleaned_lines = []

    for line in text.splitlines():
        normalized = normalize_line(line)

        if normalized and normalized in repeated_lines:
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def remove_control_characters(text: str) -> str:
    """
    Supprime les caractères de contrôle inutiles tout en conservant
    les tabulations et retours à la ligne utiles.
    """
    return "".join(
        char
        for char in text
        if char in "\n\t" or ord(char) >= 32
    )


def clean_text(
    text: str,
    repeated_lines: set[str] | None = None,
) -> str:
    """
    Pipeline principal de nettoyage.

    Étapes :
    1. suppression des caractères de contrôle ;
    2. suppression éventuelle des en-têtes/pieds répétés ;
    3. normalisation des espaces.
    """
    if not text:
        return ""

    cleaned = remove_control_characters(text)

    if repeated_lines:
        cleaned = remove_repeated_lines(
            cleaned,
            repeated_lines,
        )

    cleaned = normalize_whitespace(cleaned)

    return cleaned.strip()