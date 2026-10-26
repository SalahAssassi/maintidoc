# maintidoc
Assistant documentaire multimodal et agentique pour techniciens de maintenance (RAG, VLM, LangGraph, MCP) — Projet IA Générative EMSI
# MaintiDoc — Assistant documentaire de maintenance

Projet intégrateur IA générative multimodale et agentique (EMSI, 5IIR).
Assistant RAG multimodal pour techniciens de maintenance : réponses sourcées,
analyse de photos, consultation d'historique via MCP, tickets soumis à validation humaine.
Le système ne pilote aucun équipement et ne remplace pas un technicien habilité.

## Prérequis
- uv, Python 3.11, Docker Desktop, Ollama

## Installation
```powershell
git clone https://github.com/SalahAssassi/maintidoc.git
cd maintidoc
uv sync
Copy-Item .env.example .env
```

## Structure
| Dossier | Rôle |
|---|---|
| ingestion/ | Extraction PDF, OCR, découpage, indexation |
| retrieval/ | Recherche vectorielle, fusion, reranking |
| agent/ | Chaîne RAG puis graphe LangGraph |
| api/ | Backend FastAPI |
| ui/ | Interface Streamlit |
| mcp_server/ | Serveur MCP de maintenance simulée |
| bot/ | Bot Telegram |
| eval/ | Évaluation et métriques |
| prompts/ | Prompts versionnés |
| docker/ | Dockerfiles |
| docs/ | Note de cadrage et rapports |
| tests/ | Tests automatisés |
| scripts/ | Scripts utilitaires |
| corpus/ | Inventaire du corpus (corpus.csv) |
| data/ | Données locales (non versionnées) |

## Versions
| Tag | Contenu |
|---|---|
| v0.1 | Mise en place |
| v1.0 | Assistant textuel |
| v2.0 | Assistant multimodal |
| v3.0 | Assistant agentique |
| v4.0 | Solution intégrée |