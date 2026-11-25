"""Évaluation des réponses complètes (L1.6).

Pour un échantillon de questions, on appelle la chaîne RAG complète et on mesure :
mode utilisé, citations valides / inventées / réparées, refus, durée.

Option --juge : un LLM-as-a-judge (méthode du cours) note de 1 à 5 si la réponse
est dérivée UNIQUEMENT du contexte (groundedness). Le juge est le même Qwen 3B :
c'est une indication, pas une vérité, à confirmer par une relecture humaine.

Lancement :
    uv run python -m eval.eval_answers --limite 12
    uv run python -m eval.eval_answers --limite 12 --juge
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from rag.service import NO_ANSWER, RAGService

ROOT = Path(__file__).resolve().parent
QUESTIONS = ROOT / "questions_v1.jsonl"
RESULTS_DIR = ROOT / "results"

JUDGE_PROMPT = """Vous évaluez une réponse générée par une IA à la question d'un technicien.
Métrique : la réponse doit être dérivée UNIQUEMENT des informations du contexte.

Échelle :
1 — La métrique n'est pas respectée du tout
2 — La métrique n'est respectée que dans une mesure limitée
3 — La métrique est respectée dans une bonne mesure
4 — La métrique est respectée en grande partie
5 — La métrique est entièrement respectée

###Question
{question}

###Contexte
{context}

###Réponse
{answer}

Donnez une explication courte, puis terminez par une ligne au format exact : SCORE: <chiffre de 1 à 5>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation des réponses MaintiDoc")
    parser.add_argument("--limite", type=int, default=12, help="Nombre de questions évaluées")
    parser.add_argument("--juge", action="store_true", help="Ajoute le LLM-as-a-judge (groundedness)")
    args = parser.parse_args()

    with QUESTIONS.open(encoding="utf-8") as file:
        questions = [json.loads(line) for line in file if line.strip()]
    # Échantillon varié : 3 incidents, 3 hors corpus, le reste en questions factuelles.
    by_type = {t: [q for q in questions if q["type"] == t] for t in ("incident", "fait", "hors_corpus")}
    n_fact = max(args.limite - 6, 0)
    questions = by_type["incident"][:3] + by_type["fait"][:n_fact] + by_type["hors_corpus"][:3]

    service = RAGService()
    rows = []
    for q in questions:
        response = service.answer(q["question"], role=q["role"])
        row = {
            "id": q["id"],
            "type": q["type"],
            "mode": response.mode,
            "refus": NO_ANSWER in response.answer or response.mode == "aucune_source",
            "citations_valides": len(response.citations),
            "citations_inventees": len(response.invalid_citations),
            "citations_reparees": len(response.repaired_citations),
            "duree_s": round(response.duration_s, 2),
            "reponse": response.answer,
        }

        if args.juge and response.sources and not row["refus"]:
            context = "\n\n".join(f"[{s.doc_id}, p.{s.page}] {s.content}" for s in response.sources)
            verdict = str(service.llm.invoke(
                JUDGE_PROMPT.format(question=q["question"], context=context, answer=response.answer)
            ).content)
            match = re.search(r"SCORE\s*:\s*([1-5])", verdict)
            row["groundedness"] = int(match.group(1)) if match else None
            row["juge"] = verdict.strip()[-400:]

        rows.append(row)
        print(
            f"{q['id']} [{q['type']:<11}] mode={row['mode']:<10} refus={row['refus']!s:<5} "
            f"cit={row['citations_valides']}/{row['citations_inventees']}inv/{row['citations_reparees']}rep "
            f"{row['duree_s']}s" + (f" ground={row.get('groundedness')}" if args.juge else "")
        )

    in_corpus = [r for r in rows if r["type"] != "hors_corpus"]
    out_corpus = [r for r in rows if r["type"] == "hors_corpus"]
    summary = {
        "questions": len(rows),
        "mode_depannage": sum(r["mode"] == "depannage" for r in rows),
        "mode_generation": sum(r["mode"] == "generation" for r in rows),
        "reponses_corpus_avec_citation_valide": f"{sum(r['citations_valides'] > 0 for r in in_corpus)}/{len(in_corpus)}",
        "reponses_avec_citation_inventee": sum(r["citations_inventees"] > 0 for r in rows),
        "refus_hors_corpus": f"{sum(r['refus'] for r in out_corpus)}/{len(out_corpus)}",
        "duree_moyenne_s": round(statistics.mean(r["duree_s"] for r in rows), 2) if rows else None,
    }
    scores = [r["groundedness"] for r in rows if r.get("groundedness")]
    if scores:
        summary["groundedness_moyenne"] = round(statistics.mean(scores), 2)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / ("answers_v1_juge.json" if args.juge else "answers_v1.json")
    out.write_text(json.dumps({"resume": summary, "details": rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== RÉSUMÉ ===")
    for key, value in summary.items():
        print(f"{key:<40} {value}")
    print(f"\nDétails : {out}")


if __name__ == "__main__":
    main()
