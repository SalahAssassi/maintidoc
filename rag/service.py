"""Service RAG principal de MaintiDoc (T1.4).

Deux modes de réponse :

- dépannage : si la recherche ramène des chunks "incident" (tableaux
  causes/remèdes), les symptômes sont choisis par similarité sémantique
  (BGE-M3) entre la question et le NOM de chaque symptôme ; le code restitue
  ensuite toutes les causes et tous les remèdes de ces symptômes, mot pour
  mot, avec la bonne page. Aucune cause ne peut être oubliée ni aucun remède
  inventé.

  Pourquoi pas le LLM pour ce choix ? Mesuré le 25/11/2026 : Qwen2.5 3B
  choisissait des symptômes faux ou aucun ; BGE-M3 place le bon symptôme
  en tête dans 5 questions sur 6 et dans les 2 premiers dans 6 sur 6
  (scripts/diag_symptomes.py).

- génération : pour les autres questions, le LLM rédige une réponse à
  partir des extraits, avec des citations vérifiées après coup.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from langchain_ollama import ChatOllama, OllamaEmbeddings

from config import settings
from retrieval.vector_store import SearchResult, VectorStore

DEFAULT_TOP_K = 5
DEFAULT_ROLE = "technicien"
INCIDENT_POOL_K = 20  # chunks examinés pour retrouver tous ceux d'un tableau de dépannage
SYMPTOM_MARGIN = 0.03  # on garde les symptômes à moins de 0,03 du meilleur score
MAX_SYMPTOMS = 3

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
GENERATION_PROMPT = PROMPTS_DIR / "rag_v1.txt"

NO_ANSWER = "Les documents disponibles ne permettent pas de répondre avec suffisamment de certitude."
UNVERIFIED = "[source non vérifiée]"
TRUNCATED_NOTE = "(Réponse abrégée : la génération a atteint sa longueur maximale.)"
SAFETY_NOTE = (
    "Sécurité : avant toute intervention, respecter les consignes de sécurité "
    "du constructeur figurant dans la notice."
)

# Reconnaît [P008, p.51], [C001, p 12], [T000,p.3]...
CITATION_RE = re.compile(r"\[([A-Z]\d{3})\s*,\s*p\.?\s*(\d+)\]")


@dataclass
class RAGResponse:
    """Réponse produite par le pipeline RAG."""

    question: str
    answer: str
    sources: list[SearchResult]
    mode: str = "generation"
    selection: str | None = None  # symptômes retenus et leurs scores de similarité
    repaired_citations: list[str] = field(default_factory=list)  # ex. "[L008, p.12] -> [P008, p.12]"
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    duration_s: float = 0.0


@dataclass
class Symptom:
    """Un symptôme d'un tableau de dépannage et ses causes/remèdes."""

    doc_id: str
    document: str
    name: str
    items: list[tuple[str, str, str]] = field(default_factory=list)  # (cause, remède, référence)


def parse_incident_chunk(result: SearchResult) -> Symptom | None:
    """Relit un chunk 'incident' produit par ingestion/chunking.py."""
    lines = result.content.splitlines()
    name = next((l.split("Symptôme :", 1)[1].strip() for l in lines if "Symptôme :" in l), None)
    if not name:
        return None
    document = f"{result.doc_id} - {result.equipement}" if result.equipement else result.doc_id

    symptom = Symptom(doc_id=result.doc_id, document=document, name=name)
    reference = f"[{result.doc_id}, p.{result.page}]"
    cause = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("- Cause :"):
            cause = stripped.removeprefix("- Cause :").strip()
        elif stripped.startswith("Remède :") and cause:
            symptom.items.append((cause, stripped.removeprefix("Remède :").strip(), reference))
            cause = None
    return symptom


class RAGService:
    """Pipeline RAG MaintiDoc."""

    def __init__(self) -> None:
        self.store = VectorStore()
        self.embedder = OllamaEmbeddings(
            model=settings.embed_model,
            base_url=settings.ollama_base_url,
        )
        self.llm = ChatOllama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=0.1,
            num_ctx=8192,  # évite que le début du prompt soit tronqué
            num_predict=500,  # plafonne la longueur de la réponse
            repeat_penalty=1.15,  # casse les boucles de répétition
        )
        self.generation_template = GENERATION_PROMPT.read_text(encoding="utf-8")

    # ------------------------------------------------------------------ recherche

    def _search(self, embedding: list[float], role: str, top_k: int, doc_id: str | None) -> list[SearchResult]:
        return self.store.search(embedding=embedding, role=role, limit=top_k, doc_id=doc_id)

    def retrieve(
        self,
        question: str,
        role: str = DEFAULT_ROLE,
        top_k: int = DEFAULT_TOP_K,
        doc_id: str | None = None,
    ) -> list[SearchResult]:
        """Recherche les chunks pertinents, filtrés par rôle (et par document si doc_id)."""
        if not question.strip():
            raise ValueError("La question ne peut pas être vide.")
        if top_k < 1:
            raise ValueError("top_k doit être supérieur à 0.")
        return self._search(self.embedder.embed_query(question), role, top_k, doc_id)

    # ------------------------------------------------------------------ outils communs

    @staticmethod
    def reference(result: SearchResult) -> str:
        """Référence citable d'un extrait, au format [P008, p.51]."""
        return f"[{result.doc_id}, p.{result.page}]"

    @staticmethod
    def repair_citations(answer: str, sources: list[SearchResult]) -> tuple[str, list[str]]:
        """Corrige une citation quasi exacte (ex. [L008, p.12] -> [P008, p.12]).

        Uniquement si UNE seule source a la même page et un identifiant qui
        ne diffère que d'un caractère. Toute réparation est renvoyée pour être
        affichée : rien n'est corrigé en silence.
        """
        allowed = {(s.doc_id, int(s.page)) for s in sources}
        repaired: list[str] = []

        def fix(match: re.Match) -> str:
            doc, page = match.group(1), int(match.group(2))
            if (doc, page) in allowed:
                return match.group(0)
            candidates = [
                d for d, p in allowed
                if p == page and len(d) == len(doc) and sum(a != b for a, b in zip(d, doc)) == 1
            ]
            if len(candidates) != 1:
                return match.group(0)
            fixed = f"[{candidates[0]}, p.{page}]"
            repaired.append(f"{match.group(0)} -> {fixed}")
            return fixed

        return CITATION_RE.sub(fix, answer), list(dict.fromkeys(repaired))

    @staticmethod
    def check_citations(answer: str, sources: list[SearchResult]) -> tuple[list[str], list[str]]:
        """Sépare les citations de la réponse en valides (présentes dans les sources) et inventées."""
        allowed = {(s.doc_id, int(s.page)) for s in sources}
        found = []
        for doc, page in CITATION_RE.findall(answer):
            ref = (doc, int(page))
            if ref not in found:
                found.append(ref)
        valid = [f"[{d}, p.{p}]" for d, p in found if (d, p) in allowed]
        invalid = [f"[{d}, p.{p}]" for d, p in found if (d, p) not in allowed]
        return valid, invalid

    # ------------------------------------------------------------------ mode dépannage

    def collect_symptoms(self, results: list[SearchResult]) -> list[Symptom]:
        """Regroupe les chunks incident par (document, symptôme), dans l'ordre de pertinence."""
        symptoms: dict[tuple[str, str], Symptom] = {}
        for result in results:
            if result.chunk_type != "incident":
                continue
            parsed = parse_incident_chunk(result)
            if parsed is None:
                continue
            key = (parsed.doc_id, parsed.name)
            if key in symptoms:
                symptoms[key].items.extend(parsed.items)
            else:
                symptoms[key] = parsed
        return list(symptoms.values())

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm = (sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5)
        return dot / norm if norm else 0.0

    def select_symptoms(self, embedding: list[float], symptoms: list[Symptom]) -> tuple[list[int], str]:
        """Choisit les symptômes les plus proches de la question (similarité BGE-M3).

        On garde le meilleur, plus ceux à moins de SYMPTOM_MARGIN de lui
        (au plus MAX_SYMPTOMS). Renvoie les numéros (à partir de 1) et un
        résumé lisible des scores, pour la traçabilité.
        """
        if not symptoms:
            return [], ""
        name_vectors = self.embedder.embed_documents([s.name for s in symptoms])
        scores = [self._cosine(embedding, v) for v in name_vectors]
        ranked = sorted(range(len(symptoms)), key=lambda i: scores[i], reverse=True)
        best = scores[ranked[0]]
        selected = [i + 1 for i in ranked if best - scores[i] <= SYMPTOM_MARGIN][:MAX_SYMPTOMS]
        detail = " ; ".join(
            f"{'*' if i + 1 in selected else ' '}{symptoms[i].name} {scores[i]:.3f}" for i in ranked[:4]
        )
        return selected, detail

    def render_troubleshooting(self, symptoms: list[Symptom]) -> str:
        """Construit la réponse à partir des chunks, sans reformulation."""
        several_docs = len({s.doc_id for s in symptoms}) > 1
        blocks = []
        for symptom in symptoms:
            title = f"Symptôme : {symptom.name}"
            if several_docs:
                title += f" ({symptom.document})"
            lines = [title]
            seen = set()
            for cause, remedy, reference in symptom.items:
                if (cause, remedy) in seen:
                    continue
                seen.add((cause, remedy))
                lines.append(f"- {cause} → {remedy} {reference}")
            blocks.append("\n".join(lines))
        blocks.append(SAFETY_NOTE)
        return "\n\n".join(blocks)

    def answer_troubleshooting(
        self,
        question: str,
        embedding: list[float],
        results: list[SearchResult],
        role: str,
        doc_id: str | None,
    ) -> tuple[str | None, list[SearchResult], str]:
        """Mode dépannage.

        Renvoie (réponse, sources, détail de la sélection). La réponse vaut
        None si aucun symptôme n'a pu être lu : on se replie alors sur la génération.
        """
        # On élargit la recherche pour récupérer TOUS les chunks des tableaux concernés.
        docs = {r.doc_id for r in results if r.chunk_type == "incident"}
        pool = [
            r for r in self._search(embedding, role, INCIDENT_POOL_K, doc_id)
            if r.chunk_type == "incident" and r.doc_id in docs
        ]
        by_id = {r.id: r for r in results + pool if r.chunk_type == "incident"}
        incident_results = list(by_id.values())

        candidates = self.collect_symptoms(incident_results)
        selected, detail = self.select_symptoms(embedding, candidates)
        if not selected:
            return None, [], detail

        chosen = [candidates[i - 1] for i in selected]
        used_ids = {
            r.id for r in incident_results
            if (r.doc_id, (parse_incident_chunk(r) or Symptom("", "", "")).name)
            in {(s.doc_id, s.name) for s in chosen}
        }
        sources = [r for r in incident_results if r.id in used_ids]
        return self.render_troubleshooting(chosen), sources, detail

    # ------------------------------------------------------------------ mode génération

    def build_context(self, results: list[SearchResult]) -> str:
        """Chaque extrait est étiqueté avec la référence exacte que le modèle doit recopier."""
        blocks = []
        for result in results:
            header = (
                f"{self.reference(result)} "
                f"(section : {result.section or 'inconnue'} ; type : {result.chunk_type})"
            )
            blocks.append(f"{header}\n{result.content}")
        return "\n\n---\n\n".join(blocks)

    def generate(self, question: str, results: list[SearchResult]) -> str:
        prompt = self.generation_template.format(context=self.build_context(results), question=question)
        message = self.llm.invoke(prompt)
        text = str(message.content).strip()
        truncated = message.response_metadata.get("done_reason") == "length"

        # Boucles de répétition : on ne garde qu'une fois chaque paragraphe.
        paragraphs, seen = [], set()
        for paragraph in re.split(r"\n\s*\n", text):
            key = re.sub(r"\W+", " ", CITATION_RE.sub("", paragraph)).strip().lower()
            if key and key not in seen:
                seen.add(key)
                paragraphs.append(paragraph.strip())
        if truncated and len(paragraphs) > 1:
            paragraphs = paragraphs[:-1] + [TRUNCATED_NOTE]  # dernier paragraphe coupé net
        text = "\n\n".join(paragraphs)

        # Nettoyages déterministes des défauts fréquents des petits modèles
        if text.startswith(question.strip()):
            text = text[len(question.strip()):].lstrip(" :\n")
        if NO_ANSWER in text:
            remainder = CITATION_RE.sub("", text.replace(NO_ANSWER, "")).strip(" .\n")
            # Refus seul (éventuellement suivi d'une citation) -> refus propre ;
            # refus ajouté après une vraie réponse -> on garde la réponse.
            text = NO_ANSWER if len(remainder) < 20 else text.replace(NO_ANSWER, "").strip()
        return text

    # ------------------------------------------------------------------ point d'entrée

    def answer(
        self,
        question: str,
        role: str = DEFAULT_ROLE,
        top_k: int = DEFAULT_TOP_K,
        doc_id: str | None = None,
    ) -> RAGResponse:
        """Question -> embedding -> pgvector -> (dépannage | génération) -> réponse citée et vérifiée."""
        start = time.perf_counter()
        if not question.strip():
            raise ValueError("La question ne peut pas être vide.")
        if top_k < 1:
            raise ValueError("top_k doit être supérieur à 0.")

        embedding = self.embedder.embed_query(question)
        results = self._search(embedding, role, top_k, doc_id)

        if not results:
            return RAGResponse(
                question=question,
                answer="Aucune source documentaire accessible n'a été trouvée.",
                sources=[],
                mode="aucune_source",
                duration_s=time.perf_counter() - start,
            )

        mode, answer_text, sources, selection = "generation", None, results, None
        incident_share = sum(r.chunk_type == "incident" for r in results) / len(results)
        if results[0].chunk_type == "incident" or incident_share >= 0.5:
            text, used, selection = self.answer_troubleshooting(question, embedding, results, role, doc_id)
            if text:
                mode, answer_text, sources = "depannage", text, used

        repaired: list[str] = []
        if answer_text is None:
            answer_text = self.generate(question, results)
            answer_text, repaired = self.repair_citations(answer_text, sources)

        valid, invalid = self.check_citations(answer_text, sources)
        for citation in invalid:
            # Une référence inventée ne doit jamais être présentée comme une source.
            answer_text = re.sub(
                re.escape(citation[:-1]).replace(r"\ ", r"\s*").replace(r"p\.", r"p\.?\s*") + r"\]",
                UNVERIFIED,
                answer_text,
            )
        return RAGResponse(
            question=question,
            answer=answer_text,
            sources=sources,
            mode=mode,
            selection=selection,
            repaired_citations=repaired,
            citations=valid,
            invalid_citations=invalid,
            duration_s=time.perf_counter() - start,
        )


def print_response(response: RAGResponse) -> None:
    """Affiche proprement une réponse RAG."""
    line = "=" * 70
    print(f"\n{line}\nQUESTION\n{line}\n{response.question}")
    print(f"\n{line}\nRÉPONSE (mode : {response.mode})\n{line}\n{response.answer}")
    if response.selection:
        print(f"\n[Symptômes retenus (*) par similarité : {response.selection}]")

    print(f"\n{line}\nCITATIONS\n{line}")
    print(f"Valides   : {', '.join(response.citations) or 'aucune'}")
    print(f"Inventées : {', '.join(response.invalid_citations) or 'aucune'}")
    if response.repaired_citations:
        print(f"Réparées  : {', '.join(response.repaired_citations)}")
    if not response.citations and NO_ANSWER not in response.answer:
        print("ATTENTION : la réponse ne contient aucune citation vérifiable.")

    print(f"\n{line}\nSOURCES RETROUVÉES\n{line}")
    if not response.sources:
        print("Aucune source.")
    for index, source in enumerate(response.sources, start=1):
        print(
            f"{index}. [{source.doc_id}, p.{source.page}] "
            f"{source.section or 'section inconnue'} | {source.chunk_type} "
            f"| accès={source.niveau_acces} | distance={source.distance:.3f}"
        )
    print(f"\nDurée totale : {response.duration_s:.1f} s")
