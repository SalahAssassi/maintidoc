"""Service RAG principal de MaintiDoc."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_ollama import ChatOllama, OllamaEmbeddings

from config import settings
from retrieval.vector_store import SearchResult, VectorStore

DEFAULT_TOP_K = 5
DEFAULT_ROLE = "technicien"


@dataclass
class RAGResponse:
    """Réponse produite par le pipeline RAG."""

    question: str
    answer: str
    sources: list[SearchResult]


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
        )

    def retrieve(
        self,
        question: str,
        role: str = DEFAULT_ROLE,
        top_k: int = DEFAULT_TOP_K,
        doc_id: str | None = None,
    ) -> list[SearchResult]:
        """
        Recherche les chunks pertinents.

        Si doc_id est fourni, la recherche est limitée
        à ce document.
        """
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
    def build_context(results: list[SearchResult]) -> str:
        """
        Construit le contexte transmis au LLM.

        Chaque extrait contient sa référence documentaire
        afin de permettre au modèle de produire des citations.
        """
        blocks: list[str] = []

        for index, result in enumerate(results, start=1):
            reference = (
                f"[SOURCE {index}] "
                f"Document={result.doc_id} "
                f"| Page={result.page} "
                f"| Section={result.section or 'inconnue'} "
                f"| Type={result.chunk_type}"
            )
            blocks.append(f"{reference}\n{result.content}")

        return "\n\n".join(blocks)

    @staticmethod
    def build_prompt(question: str, context: str) -> str:
        """Construit le prompt envoyé au LLM."""

        return f"""
Tu es MaintiDoc, un assistant documentaire spécialisé
dans la maintenance industrielle.

Tu aides les techniciens à comprendre les documents
techniques concernant notamment les pompes et les
compresseurs.

RÈGLES OBLIGATOIRES :

1. Réponds uniquement à partir du CONTEXTE fourni.

2. N'invente aucune procédure, valeur technique,
   référence ou information absente du contexte.

3. Si les documents ne permettent pas de répondre,
   dis clairement :
   "Les documents disponibles ne permettent pas de
   répondre avec suffisamment de certitude."

4. Lorsque tu utilises une information provenant
   d'une source, cite-la avec le format :
   [DOC_ID, p.X]

5. Une réponse peut utiliser plusieurs sources.

6. Ne prétends jamais avoir exécuté une opération
   physique sur un équipement.

7. Ne donne jamais l'impression que tu contrôles
   automatiquement une machine.

8. Réponds en français sauf demande contraire
   de l'utilisateur.

9. Sois précis, clair et utile pour un technicien.

10. Pour une opération potentiellement dangereuse,
    rappelle de suivre les consignes de sécurité
    du constructeur présentes dans la documentation.

11. N'invente jamais une citation.

12. Une citation doit obligatoirement correspondre
    à un Document et une Page présents dans le
    CONTEXTE DOCUMENTAIRE.

13. Si plusieurs sources donnent la même information,
    tu peux citer plusieurs références.

CONTEXTE DOCUMENTAIRE :

{context}

QUESTION :

{question}

RÉPONSE :
""".strip()

    def answer(
        self,
        question: str,
        role: str = DEFAULT_ROLE,
        top_k: int = DEFAULT_TOP_K,
        doc_id: str | None = None,
    ) -> RAGResponse:
        """
        Exécute le pipeline RAG complet :
        question -> embedding -> recherche pgvector
        -> contexte documentaire -> Qwen -> réponse avec citations.
        """
        results = self.retrieve(
            question=question,
            role=role,
            top_k=top_k,
            doc_id=doc_id,
        )

        if not results:
            return RAGResponse(
                question=question,
                answer="Aucune source documentaire accessible n'a été trouvée.",
                sources=[],
            )

        context = self.build_context(results)
        prompt = self.build_prompt(question=question, context=context)
        response = self.llm.invoke(prompt)

        return RAGResponse(
            question=question,
            answer=str(response.content).strip(),
            sources=results,
        )


def print_response(response: RAGResponse) -> None:
    """Affiche proprement une réponse RAG."""

    print()
    print("=" * 70)
    print("QUESTION")
    print("=" * 70)
    print(response.question)

    print()
    print("=" * 70)
    print("RÉPONSE")
    print("=" * 70)
    print(response.answer)

    print()
    print("=" * 70)
    print("SOURCES RETROUVÉES")
    print("=" * 70)

    if not response.sources:
        print("Aucune source.")
        return

    for index, source in enumerate(response.sources, start=1):
        print(
            f"{index}. "
            f"[{source.doc_id}, p.{source.page}] "
            f"{source.section or 'section inconnue'} "
            f"| {source.chunk_type} "
            f"| accès={source.niveau_acces} "
            f"| distance={source.distance:.3f}"
        )