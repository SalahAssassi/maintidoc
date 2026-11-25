CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    titre TEXT NOT NULL,
    famille TEXT NOT NULL,
    equipement TEXT NOT NULL,
    version TEXT NOT NULL,
    langue TEXT NOT NULL,
    source TEXT NOT NULL,
    licence TEXT NOT NULL,
    niveau_acces TEXT NOT NULL,
    fichier TEXT NOT NULL,
    sha256 TEXT,
    pages INTEGER,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    page INTEGER NOT NULL,
    section TEXT,
    chunk_type TEXT NOT NULL,
    niveau_acces TEXT NOT NULL,
    langue TEXT,
    famille TEXT,
    equipement TEXT,
    version TEXT,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL UNIQUE,
    embedding VECTOR(1024) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id
    ON chunks(doc_id);

CREATE INDEX IF NOT EXISTS idx_chunks_niveau_acces
    ON chunks(niveau_acces);

CREATE INDEX IF NOT EXISTS idx_chunks_chunk_type
    ON chunks(chunk_type);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks
    USING hnsw (embedding vector_cosine_ops);