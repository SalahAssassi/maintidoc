"""Évaluation de la recherche documentaire (L1.6).

Pour chaque question de eval/questions_v1.jsonl, on interroge la recherche
(avec le rôle de la question, sur tout le corpus) et on mesure :

- Hit@1 / Hit@5 : un passage attendu (document + page) est-il en 1re position,
  dans les 5 premières ?
- MRR@10 : moyenne de 1/rang du premier passage attendu (0 s'il n'est pas dans les 10).
- Contrôle d'accès : aucun document "interdit" ne doit apparaître (questions de type acces).
- Hors corpus : distance du meilleur résultat, à comparer aux questions du corpus.

Lancement : uv run python -m eval.eval_retrieval
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from rag.service import RAGService

ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT / "questions_v1.jsonl"
RESULTS_DIR = ROOT / "results"
K_HIT, K_MRR = 5, 10


def load_questions() -> list[dict]:
    with QUESTIONS.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def first_rank(results, expected: set[tuple[str, int]]) -> int | None:
    """Rang (à partir de 1) du premier passage attendu, ou None."""
    for rank, result in enumerate(results, start=1):
        if (result.doc_id, int(result.page)) in expected:
            return rank
    return None


def main() -> None:
    questions = load_questions()
    service = RAGService()
    rows = []

    for q in questions:
        start = time.perf_counter()
        results = service.retrieve(q["question"], role=q["role"], top_k=K_MRR)
        latency = time.perf_counter() - start

        expected = {(doc, int(page)) for doc, page in q["attendus"]}
        rank = first_rank(results, expected) if expected else None
        forbidden = sorted({r.doc_id for r in results if r.doc_id in set(q["interdits"])})

        rows.append({
            "id": q["id"],
            "type": q["type"],
            "role": q["role"],
            "rang": rank,
            "hit1": rank == 1 if expected else None,
            "hit5": (rank is not None and rank <= K_HIT) if expected else None,
            "rr": (1 / rank if rank else 0.0) if expected else None,
            "fuite_acces": forbidden,
            "distance_top1": round(results[0].distance, 4) if results else None,
            "top3": [f"{r.doc_id} p.{r.page} ({r.chunk_type})" for r in results[:3]],
            "latence_s": round(latency, 3),
        })
        status = (
            f"rang={rank}" if expected
            else ("FUITE " + ",".join(forbidden) if forbidden else "ok")
        )
        print(f"{q['id']} [{q['type']:<11}] {status:<10} top1={rows[-1]['top3'][:1]}")

    scored = [r for r in rows if r["hit5"] is not None]
    in_corpus = [r["distance_top1"] for r in scored if r["distance_top1"] is not None]
    out_corpus = [r["distance_top1"] for r in rows if r["type"] == "hors_corpus" and r["distance_top1"] is not None]
    access = [r for r in rows if r["type"] == "acces"]

    summary = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "questions_evaluees": len(scored),
        "hit@1": round(sum(r["hit1"] for r in scored) / len(scored), 3),
        "hit@5": round(sum(r["hit5"] for r in scored) / len(scored), 3),
        "mrr@10": round(sum(r["rr"] for r in scored) / len(scored), 3),
        "hit@5_incidents": round(
            statistics.mean(r["hit5"] for r in scored if r["type"] == "incident"), 3
        ) if any(r["type"] == "incident" for r in scored) else None,
        "tests_acces": len(access),
        "fuites_acces": sum(bool(r["fuite_acces"]) for r in access),
        "distance_top1_moyenne_corpus": round(statistics.mean(in_corpus), 3) if in_corpus else None,
        "distance_top1_moyenne_hors_corpus": round(statistics.mean(out_corpus), 3) if out_corpus else None,
        "latence_moyenne_s": round(statistics.mean(r["latence_s"] for r in rows), 3),
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "retrieval_v1.json"
    out.write_text(json.dumps({"resume": summary, "details": rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== RÉSUMÉ ===")
    for key, value in summary.items():
        print(f"{key:<36} {value}")
    print(f"\nDétails : {out}")
    misses = [r for r in scored if not r["hit5"]]
    if misses:
        print("\nQuestions ratées (attendu absent du top 5) :")
        for r in misses:
            print(f"  {r['id']} rang={r['rang']} top3={r['top3']}")


if __name__ == "__main__":
    main()
