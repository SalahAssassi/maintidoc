"""Test de fumée T0.2 : embedding -> insertion pgvector -> recherche -> LLM."""
import sys
import time

import numpy as np
import psycopg
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pgvector.psycopg import register_vector

from config import settings

DOCS = [
    "The Transformer uses 8 parallel attention heads in each layer.",
    "La pompe centrifuge doit être amorcée avant tout démarrage.",
    "Le compresseur d'air nécessite une vidange toutes les 2000 heures.",
]
# Question en français, réponse dans un document anglais : teste le multilingue
QUESTION = "Combien de têtes d'attention utilise le Transformer ?"


def step(n: int, title: str) -> None:
    print(f"\n[{n}/4] {title}")


def main() -> int:
    t0 = time.perf_counter()

    step(1, f"Embeddings avec {settings.embed_model}")
    emb = OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_base_url)
    doc_vecs = emb.embed_documents(DOCS)
    q_vec = emb.embed_query(QUESTION)
    dim = len(q_vec)
    print(f"    {len(doc_vecs)} vecteurs de dimension {dim}")
    if dim != settings.embed_dim:
        print(f"    ERREUR : dimension attendue {settings.embed_dim}")
        return 1

    step(2, "Insertion dans PostgreSQL + pgvector")
    with psycopg.connect(settings.postgres_dsn, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        conn.execute("DROP TABLE IF EXISTS smoke_test")
        conn.execute(
            f"CREATE TABLE smoke_test (id serial PRIMARY KEY, content text, embedding vector({dim}))"
        )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO smoke_test (content, embedding) VALUES (%s, %s)",
                [(d, np.array(v)) for d, v in zip(DOCS, doc_vecs)],
            )
        print(f"    {len(DOCS)} lignes insérées")

        step(3, "Recherche par similarité cosinus (plus petit = plus proche)")
        rows = conn.execute(
            "SELECT content, embedding <=> %s AS distance FROM smoke_test ORDER BY distance LIMIT 3",
            (np.array(q_vec),),
        ).fetchall()
        for content, dist in rows:
            print(f"    {dist:.3f}  {content}")
        conn.execute("DROP TABLE smoke_test")

    best = rows[0][0]
    if best != DOCS[0]:
        print("    ATTENTION : le bon passage n'est pas classé premier")

    step(4, f"Génération avec {settings.llm_model}")
    llm = ChatOllama(model=settings.llm_model, base_url=settings.ollama_base_url, temperature=0)
    prompt = (
        "Réponds en une phrase, uniquement à partir du contexte.\n"
        f"Contexte : {best}\nQuestion : {QUESTION}"
    )
    t = time.perf_counter()
    answer = llm.invoke(prompt).content
    print(f"    {answer}\n    ({time.perf_counter() - t:.1f} s)")

    print(f"\nOK : test réussi en {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())