"""T0.3 : vérifie corpus/corpus.csv et les PDF de data/raw, et produit des statistiques."""
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "corpus" / "corpus.csv"
RAW = ROOT / "data" / "raw"

COLONNES = ["doc_id", "titre", "famille", "equipement", "version", "langue",
            "source", "licence", "niveau_acces", "fichier"]
VALEURS = {
    "famille": {"pompe", "compresseur", "test"},
    "langue": {"fr", "en"},
    "niveau_acces": {"public", "technicien", "chef_equipe"},
    "licence": {"domaine_public_us_gov", "doc_constructeur_diffusion_publique",
                "fourni_par_enseignant"},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def lire_csv() -> list[dict]:
    texte = CSV_PATH.read_text(encoding="utf-8-sig")
    sep = ";" if texte.splitlines()[0].count(";") > texte.splitlines()[0].count(",") else ","
    return list(csv.DictReader(texte.splitlines(), delimiter=sep))


def main() -> int:
    rows = lire_csv()
    erreurs = []
    manquantes = [c for c in COLONNES if c not in rows[0]] if rows else COLONNES
    if manquantes:
        print(f"ERREUR : colonnes manquantes {manquantes}")
        return 1

    ids, hashes = set(), {}
    stats = Counter()
    print(f"{'doc_id':7} {'pages':>5} {'caract.':>9} {'images':>6} {'OCR?':>5}  titre")
    for r in rows:
        did = r["doc_id"].strip()
        if did in ids:
            erreurs.append(f"{did} : identifiant en double")
        ids.add(did)
        for col, autorisees in VALEURS.items():
            if r[col].strip() not in autorisees:
                erreurs.append(f"{did} : {col}='{r[col]}' non autorisé")
        chemin = RAW / r["fichier"].strip()
        if not chemin.exists():
            erreurs.append(f"{did} : fichier introuvable {chemin}")
            continue

        doc = fitz.open(chemin)
        pages = doc.page_count
        textes = [p.get_text() for p in doc]
        caracteres = sum(len(t) for t in textes)
        images = sum(len(p.get_images(full=True)) for p in doc)
        pages_vides = sum(1 for t in textes if len(t.strip()) < 50)
        ocr = "OUI" if pages_vides > pages / 2 else "non"
        doc.close()

        h = sha256(chemin)
        if h in hashes:
            erreurs.append(f"{did} : même fichier que {hashes[h]}")
        hashes[h] = did

        stats[r["famille"]] += 1
        stats["pages"] += pages
        stats["images"] += images
        stats["ocr"] += ocr == "OUI"
        print(f"{did:7} {pages:5} {caracteres:9} {images:6} {ocr:>5}  {r['titre'][:45]}")

    hors_test = stats["pompe"] + stats["compresseur"]
    print(f"\nPompes : {stats['pompe']} | Compresseurs : {stats['compresseur']} | "
          f"Total hors test : {hors_test} (objectif 30 à 50)")
    print(f"Pages : {stats['pages']} | Images : {stats['images']} | PDF à OCR : {stats['ocr']}")
    niveaux = Counter(r["niveau_acces"] for r in rows)
    print(f"Niveaux d'accès : {dict(niveaux)}")

    if erreurs:
        print("\nERREURS :")
        for e in erreurs:
            print(f"  - {e}")
        return 1
    print("\nOK : corpus cohérent")
    return 0


if __name__ == "__main__":
    sys.exit(main())