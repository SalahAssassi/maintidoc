"""Lecture des tableaux d'incidents en matrice (T1.4).

Beaucoup de notices constructeur présentent le dépannage sous forme de matrice :

    A B C D ... | Cause possible | Remèdes
    ✘ - - - ... | Mauvais sens   | Contrôler le raccordement...

Les lettres A, B, C... désignent des symptômes définis dans une légende
placée au-dessus du tableau ("A  Débit de la pompe trop faible"), et une croix
indique que la cause de la ligne peut produire ce symptôme.

L'extraction texte classique perd l'alignement des croix sous les lettres :
le lien symptôme -> cause -> remède disparaît. Ce module relit le tableau à
partir de la POSITION de chaque mot sur la page et reconstruit des lignes
explicites : {symptomes: [...], cause: "...", remede: "..."}.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pymupdf

MARKS = {"✘", "✗", "✕", "×", "x", "X"}  # croix : le symptôme est concerné
EMPTY = {"-", "–"}                      # tiret : colonne vide
LETTER_RE = re.compile(r"^[A-Z]$")
FOOTNOTE_RE = re.compile(r"^(\d{1,2})\)$")            # début de note : "9)"
FOOTNOTE_REF_RE = re.compile(r"(?<=[^\s\d(])(\d{1,2})\)")  # renvoi collé : "roue.9)"

MIN_HEADER_LETTERS = 4   # en-tête : au moins 4 lettres isolées sur une ligne
LINE_TOLERANCE = 3.0     # mots à moins de 3 pt d'écart vertical = même ligne
MARK_TOLERANCE = 6.0     # une croix appartient à une lettre si son centre est à moins de 6 pt
MAX_GAP = 18.0           # un écart vertical plus grand signale la fin du tableau


def _group_lines(words: list[tuple]) -> list[dict]:
    """Regroupe les mots PyMuPDF par ligne visuelle, triés de gauche à droite."""
    lines: list[dict] = []
    for w in sorted(words, key=lambda w: (w[1], w[0])):
        for line in lines:
            if abs(line["y"] - w[1]) <= LINE_TOLERANCE:
                line["words"].append(w)
                break
        else:
            lines.append({"y": w[1], "words": [w]})
    for line in lines:
        line["words"].sort(key=lambda w: w[0])
    return sorted(lines, key=lambda line: line["y"])


def _split_glued_marks(words: list[tuple]) -> list[tuple]:
    """Sépare une croix collée au mot suivant : '✘Pompe' -> '✘' + 'Pompe'."""
    out = []
    for w in words:
        text = w[4]
        if len(text) > 1 and text[0] in MARKS and text[1] not in MARKS and not text[1].isspace():
            x0, y0, x1, y1 = w[:4]
            mark_x1 = x0 + 6
            out.append((x0, y0, mark_x1, y1, text[0], *w[5:]))
            out.append((mark_x1 + 1, y0, x1, y1, text[1:], *w[5:]))
        else:
            out.append(w)
    return out


def _find_legend(lines: list[dict]) -> dict[str, str]:
    """Légende : ligne commençant par une lettre seule suivie d'un libellé."""
    legend: dict[str, str] = {}
    for line in lines:
        words = line["words"]
        if len(words) < 2 or not LETTER_RE.match(words[0][4]) or LETTER_RE.match(words[1][4]):
            continue
        label = " ".join(w[4] for w in words[1:])
        if not label.startswith("Cause"):
            legend.setdefault(words[0][4], label)
    return legend


def _find_footnotes(lines: list[dict]) -> dict[str, str]:
    """Notes de bas de page : ligne commençant par '9)' suivie d'un texte."""
    notes: dict[str, str] = {}
    for line in lines:
        words = line["words"]
        match = FOOTNOTE_RE.match(words[0][4]) if words else None
        if match and len(words) >= 2:
            notes[match.group(1)] = " ".join(w[4] for w in words[1:])
    return notes


def _expand_footnotes(text: str, notes: dict[str, str]) -> str:
    """Remplace un renvoi 'roue.9)' par 'roue. (note : Prendre contact avec le fabricant.)'."""
    def replace(match: re.Match) -> str:
        note = notes.get(match.group(1))
        return f" (note : {note})" if note else ""
    return FOOTNOTE_REF_RE.sub(replace, text).strip()


def _find_header(lines: list[dict]) -> dict | None:
    """En-tête du tableau : position de chaque lettre et début des colonnes Cause / Remède."""
    for line in lines:
        letters = {w[4]: (w[0] + w[2]) / 2 for w in line["words"] if LETTER_RE.match(w[4])}
        if len(letters) < MIN_HEADER_LETTERS:
            continue
        x_cause = next((w[0] for w in line["words"] if w[4].startswith("Cause")), None)
        x_rem = next((w[0] for w in line["words"] if w[4].startswith("Remède")), None)
        if x_cause is None or x_rem is None:
            continue  # sans les deux colonnes, ce n'est pas un tableau de dépannage
        return {"letters": letters, "x_cause": x_cause, "x_rem": x_rem, "y": line["y"]}
    return None


@dataclass
class IncidentTableReader:
    """Lit les tableaux d'incidents page par page.

    La légende peut se trouver sur la page qui précède le tableau, et le
    tableau peut se poursuivre sur la page suivante : le lecteur garde donc
    la légende et l'en-tête du tableau en cours.
    """

    _table_legend: dict[str, str] = field(default_factory=dict)
    _footnotes: dict[str, str] = field(default_factory=dict)
    _previous_page_legend: dict[str, str] = field(default_factory=dict)
    _header: dict | None = None
    _header_page: int | None = None

    def read_page(self, page: pymupdf.Page) -> list[dict]:
        """Renvoie les lignes du tableau d'incidents de la page (liste vide sinon)."""
        lines = _group_lines(_split_glued_marks(page.get_text("words")))
        page_legend = _find_legend(lines)
        self._footnotes.update(_find_footnotes(lines))

        header = _find_header(lines)
        if header:
            # La légende doit couvrir les lettres de l'en-tête : on la prend sur
            # cette page, sinon sur la page précédente.
            letters = set(header["letters"])
            if len(letters & set(page_legend)) >= len(letters) // 2:
                self._table_legend = page_legend
            elif len(letters & set(self._previous_page_legend)) >= len(letters) // 2:
                self._table_legend = self._previous_page_legend
            else:
                self._table_legend = {}
            self._header, self._header_page, y_start = header, page.number, header["y"]
        elif self._header and self._header_page == page.number - 1:
            header, y_start = self._header, 0.0  # suite du tableau de la page précédente
            self._header_page = page.number      # permet une suite sur plusieurs pages
        else:
            header = None

        self._previous_page_legend = page_legend
        if header is None:
            return []

        rows = self._read_rows(lines, header, y_start)
        if not any(row["symptomes"] for row in rows):
            return []  # aucune croix : ce n'est pas une matrice d'incidents
        return rows

    def _read_rows(self, lines: list[dict], header: dict, y_start: float) -> list[dict]:
        letters, x_rem = header["letters"], header["x_rem"]
        x_marks_max = header["x_cause"] - 2

        rows: list[dict] = []
        current: dict | None = None
        last_y: float | None = None

        for line in lines:
            if line["y"] <= y_start + 1:
                continue
            if last_y is not None and line["y"] - last_y > MAX_GAP:
                break  # notes de bas de page, pied de page

            marks = [w for w in line["words"]
                     if w[0] < x_marks_max and (w[4] in MARKS or w[4] in EMPTY)]

            if len(marks) >= len(letters) // 2:  # une nouvelle ligne du tableau commence
                symptoms = sorted(
                    letter for letter, x in letters.items()
                    if any(m[4] in MARKS and abs((m[0] + m[2]) / 2 - x) < MARK_TOLERANCE for m in marks)
                )
                current = {"lettres": symptoms, "cause": [], "remede": []}
                rows.append(current)

            if current is None:
                continue

            for w in line["words"]:
                if w[4] in MARKS or (w[4] in EMPTY and w[0] < x_marks_max) or w[2] <= x_marks_max:
                    continue  # croix, tiret de colonne vide ou mot dans la zone des lettres
                target = "remede" if w[0] >= x_rem - 2 else "cause"
                current[target].append(w[4])
            last_y = line["y"]

        return [
            {
                "symptomes": [self._table_legend.get(letter, f"Symptôme {letter}") for letter in row["lettres"]],
                "cause": _expand_footnotes(" ".join(row["cause"]), self._footnotes),
                "remede": _expand_footnotes(" ".join(row["remede"]), self._footnotes),
            }
            for row in rows
            if row["cause"]
        ]
