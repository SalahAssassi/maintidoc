"""Aide T0.3 : affiche le début de chaque PDF dont la ligne contient 'a completer'."""
import pymupdf

from scripts.check_corpus import RAW, lire_csv

for r in lire_csv():
    if "a completer" not in ",".join(r.values()):
        continue
    doc = pymupdf.open(RAW / r["fichier"])
    debut = " ".join(doc[0].get_text().split())[:300]
    print(f"\n=== {r['doc_id']}  ({doc.page_count} p.)  titre interne : {doc.metadata.get('title') or '-'}")
    print(f"    {debut}")
    doc.close()