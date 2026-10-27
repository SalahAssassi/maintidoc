"""T0.3 : télécharge les PDF listés dans corpus/corpus.csv qui manquent dans data/raw."""
import sys
import time
from pathlib import Path

import httpx

from scripts.check_corpus import RAW, lire_csv

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) MaintiDoc-corpus/0.1"}


def telecharger(url: str, dest: Path, essais: int = 3) -> str | None:
    """Renvoie None si OK, sinon le message d'erreur."""
    erreur = None
    tmp = dest.with_suffix(".part")
    for i in range(1, essais + 1):
        try:
            with httpx.stream("GET", url, headers=HEADERS, follow_redirects=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for bloc in r.iter_bytes():
                        f.write(bloc)
            with open(tmp, "rb") as f:
                if f.read(4) != b"%PDF":
                    tmp.unlink()
                    return "pas un PDF (page web ou lien mort)"
            tmp.replace(dest)
            return None
        except Exception as e:  # réseau instable : on réessaie
            erreur = f"{type(e).__name__}: {e}"
            time.sleep(3 * i)
    return erreur


def main() -> int:
    echecs = []
    for r in lire_csv():
        dest = RAW / r["fichier"].strip()
        if dest.exists():
            continue
        url = r["source"].strip()
        if not url.startswith("http"):
            echecs.append((r["doc_id"], "pas d'URL"))
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"{r['doc_id']} <- {url}")
        err = telecharger(url, dest)
        print("    OK" if err is None else f"    ECHEC : {err}")
        if err:
            echecs.append((r["doc_id"], err))

    print(f"\nTerminé. Échecs : {len(echecs)}")
    for did, err in echecs:
        print(f"  - {did} : {err}")
    return 1 if echecs else 0


if __name__ == "__main__":
    sys.exit(main())