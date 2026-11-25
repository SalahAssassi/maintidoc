"""Service RAG principal de MaintiDoc (T1.4)."""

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
PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "rag_v2.txt"
NO_ANSWER = "Les documents disponibles ne permettent pas de répondre avec suffisamment de certitude."

# Reconnaît [P008, p.51], [C001, p 12], [T000,p.3]...
CITATION_RE = re.compile(r"\[([A-Z]\d{3})\s*,\s*p\.?\s*(\d+)\]")


@dataclass
class RAGResponse:
    """Réponse produite par le pipeline RAG."""

    question: str
    answer: str
    sources: list[SearchResult]
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    duration_s: float = 0.0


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
            num_predict=800,  # plafonne la longueur de la réponse
            repeat_penalty=1.15,  # casse les boucles de répétition
        )
        self.prompt_template = PROMPT_PATH.read_text(encoding="utf-8")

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

        query_embedding = self.embedder.embed_query(question)
        return self.store.search(
            embedding=query_embedding,
            role=role,
            limit=top_k,
            doc_id=doc_id,
        )

    @staticmethod
    def reference(result: SearchResult) -> str:
        """Référence citable d'un extrait, au format [P008, p.51]."""
        return f"[{result.doc_id}, p.{result.page}]"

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

    def build_prompt(self, question: str, context: str) -> str:
        return self.prompt_template.format(context=context, question=question)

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

    def answer(
        self,
        question: str,
        role: str = DEFAULT_ROLE,
        top_k: int = DEFAULT_TOP_K,
        doc_id: str | None = None,
    ) -> RAGResponse:
        """Question -> embedding -> pgvector -> contexte -> Qwen -> réponse citée et vérifiée."""
        start = time.perf_counter()
        results = self.retrieve(question=question, role=role, top_k=top_k, doc_id=doc_id)

        if not results:
            return RAGResponse(
                question=question,
                answer="Aucune source documentaire accessible n'a été trouvée.",
                sources=[],
                duration_s=time.perf_counter() - start,
            )

        prompt = self.build_prompt(question=question, context=self.build_context(results))
        answer_text = str(self.llm.invoke(prompt).content).strip()
        valid, invalid = self.check_citations(answer_text, results)

        return RAGResponse(
            question=question,
            answer=answer_text,
            sources=results,
            citations=valid,
            invalid_citations=invalid,
            duration_s=time.perf_counter() - start,
        )


def print_response(response: RAGResponse) -> None:
    """Affiche proprement une réponse RAG."""
    line = "=" * 70
    print(f"\n{line}\nQUESTION\n{line}\n{response.question}")
    print(f"\n{line}\nRÉPONSE\n{line}\n{response.answer}")

    print(f"\n{line}\nCITATIONS\n{line}")
    print(f"Valides   : {', '.join(response.citations) or 'aucune'}")
    print(f"Inventées : {', '.join(response.invalid_citations) or 'aucune'}")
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