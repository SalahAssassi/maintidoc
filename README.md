# MaintiDoc — Assistant documentaire de maintenance

Projet intégrateur IA générative multimodale et agentique (EMSI, 5IIR — Pr. Mohamed Youssfi).

Assistant pour techniciens de maintenance (pompes centrifuges, compresseurs d'air) : réponses fondées sur la documentation constructeur, avec **références vérifiables (document et page)** et **contrôle d'accès par rôle**. Le système ne pilote aucun équipement et ne remplace pas un technicien habilité.

## État : V1 — assistant textuel

| Livrable | Contenu |
|---|---|
| L1.1 | Note de cadrage : `docs/note_de_cadrage.md` |
| L1.2 | Ingestion : extraction PyMuPDF, filtrage des langues, lecture géométrique des tableaux de dépannage, découpage LlamaIndex (`ingestion/`) |
| L1.3 | Index PostgreSQL + pgvector (BGE-M3, 1024 dim., HNSW cosinus), métadonnées et niveaux d'accès (`retrieval/`) |
| L1.4 | Chaîne RAG à deux modes, dépannage et génération, avec citations vérifiées (`rag/`) ; API FastAPI avec clés et rôles (`api/`) |
| L1.5 | Interface Streamlit, cliente de l'API (`ui/`) |
| L1.6 | Tests et évaluation : `tests/`, `eval/`, rapport `docs/rapport_tests_v1.md` |

## Prérequis

- Windows/Linux/macOS, [uv](https://docs.astral.sh/uv/), Docker Desktop, [Ollama](https://ollama.com)
- Modèles : `ollama pull bge-m3` et `ollama pull qwen2.5:3b-instruct`
- GPU conseillé (testé sur RTX 3050 4 Go)

## Installation

```powershell
git clone https://github.com/SalahAssassi/maintidoc.git
cd maintidoc
uv sync
Copy-Item .env.example .env        # puis adapter mots de passe et clés API_KEYS
docker compose up -d               # PostgreSQL + pgvector (port 5434)
```

## Construire l'index

```powershell
uv run python -m scripts.download_corpus      # télécharge les PDF listés dans corpus/corpus.csv
uv run python -m scripts.check_corpus         # contrôle du corpus
uv run python -m ingestion.extract --all      # PDF -> data/processed/*.json
uv run python -m ingestion.chunking --all     # JSON -> data/processed/chunks/*.jsonl
uv run python -m ingestion.index --all        # embeddings BGE-M3 -> pgvector
```

## Utiliser

```powershell
uv run uvicorn api.main:app --reload --port 8000   # API : http://localhost:8000/docs
uv run streamlit run ui/app.py                     # interface : http://localhost:8501
```

| Route | Rôle |
|---|---|
| `GET /health` | État de PostgreSQL, d'Ollama et des modèles |
| `GET /documents` | Documents visibles pour le rôle de la clé |
| `POST /ask` | Question → réponse, mode, citations, sources, durée |

Authentification : en-tête `X-API-Key`. Les clés et leurs rôles sont définis côté serveur (`API_KEYS` dans `.env`) : le client ne choisit jamais son rôle.

## Tester et évaluer

```powershell
uv run pytest -v                                        # 13 tests de l'API
uv run python -m eval.eval_retrieval                    # Hit@1, Hit@5, MRR@10, fuites d'accès
uv run python -m eval.eval_answers --limite 12 --juge   # citations, refus, groundedness
```

Résultats V1 (25/11/2026) : Hit@5 = 0,84, MRR@10 = 0,68, 5/5 questions de dépannage trouvées, 0 fuite d'accès, 3/3 refus hors corpus. Détails et limites : `docs/rapport_tests_v1.md`.

## Structure

| Dossier | Rôle |
|---|---|
| `ingestion/` | Extraction, nettoyage, tableaux de dépannage, découpage, indexation |
| `retrieval/` | Accès PostgreSQL + pgvector, filtrage par rôle |
| `rag/` | Chaîne RAG (modes dépannage et génération, vérification des citations) |
| `api/` | API FastAPI (authentification, schémas, routes) |
| `ui/` | Interface Streamlit |
| `prompts/` | Prompts versionnés |
| `eval/` | Jeu de questions, scripts et résultats d'évaluation |
| `tests/` | Tests automatisés (pytest) |
| `scripts/` | Corpus, test de fumée, diagnostics |
| `corpus/` | Inventaire du corpus (`corpus.csv`) |
| `docs/` | Note de cadrage, rapport de tests |
| `agent/`, `mcp_server/`, `bot/` | Prévus pour les étapes 3 et 4 |
| `data/` | Données locales (non versionnées) |

## Versions

| Tag | Contenu |
|---|---|
| v0.1 / v0.2 | Mise en place, corpus, note de cadrage |
| **v1.0** | **Assistant textuel (étape 1)** |
| v2.0 | Assistant multimodal (étape 2) |
| v3.0 | Assistant agentique et MCP (étape 3) |
| v4.0 | Solution intégrée (étape 4) |
