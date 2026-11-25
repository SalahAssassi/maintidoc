# MaintiDoc — Note de cadrage et d'architecture (L1.1)

| | |
|---|---|
| Projet | Projet intégrateur d'IA générative multimodale et agentique |
| Auteur | Salah Eddine El Assassi — 5IIR, groupe G1, site CFC (EMSI) |
| Encadrant | Pr. Mohamed Youssfi |
| Version | 1.0 — 25 novembre 2026 (fin de l'étape 1) |
| Dépôt | https://github.com/SalahAssassi/maintidoc |

---

## 1. Contexte et objectif

Les techniciens de maintenance doivent retrouver rapidement, dans des manuels volumineux et souvent multilingues, la procédure, la valeur de réglage ou la cause probable d'une panne. Ces informations sont réparties entre du texte, des tableaux de dépannage et des schémas.

**MaintiDoc** est un assistant documentaire qui :

- répond aux questions techniques à partir d'un corpus de manuels, avec des **références vérifiables** (document et page) ;
- exploite les **photographies** d'équipements et les **schémas** des documents ;
- consulte l'**historique des interventions** et les tickets ouverts via un serveur **MCP** ;
- **prépare des tickets de maintenance**, dont la création effective exige une **validation humaine explicite** ;
- est accessible depuis une interface web et une messagerie (Telegram).

Le système est construit en **quatre incréments d'une même application** (V1 à V4), conformément à la feuille de route.

## 2. Périmètre

### 2.1 Dans le périmètre

| Version | Capacité livrée |
|---|---|
| V1 — Assistant textuel | Ingestion PDF (texte, tableaux, OCR), index vectoriel avec métadonnées et droits d'accès, chaîne RAG sourcée, API FastAPI, interface Streamlit |
| V2 — Assistant multimodal | Description des figures par un VLM, recherche texte-image, fusion et reranking, reranker adapté par fine-tuning, sorties structurées (citations, incertitude, clarification) |
| V3 — Assistant agentique | Graphe LangGraph, serveur et client MCP (historique, tickets), brouillons de tickets, interruption pour approbation humaine, idempotence |
| V4 — Solution intégrée | Bot Telegram, gestion des identités, Docker Compose, tests de sécurité, évaluation sur environ 150 scénarios |

### 2.2 Hors périmètre (explicite)

- **Aucun pilotage d'équipement.** Le système ne commande, ne règle ni ne « répare » aucune machine. Le serveur MCP simule un service de maintenance (historique, tickets), pas des automates.
- **Aucun diagnostic garanti.** Les réponses sont des aides fondées sur la documentation ; elles ne remplacent pas un technicien habilité.
- **Aucune création de ticket sans approbation humaine** liée au contenu exact et à l'utilisateur.
- Pas de données réelles d'entreprise : l'historique de maintenance et les comptes utilisateurs sont simulés.

## 3. Acteurs et droits d'accès

| Rôle | Accès documentaire | Actions |
|---|---|---|
| `public` | Documents de niveau `public` | Questions documentaires |
| `technicien` | `public` + `technicien` | Questions, analyse de photo, consultation de l'historique, préparation de tickets |
| `chef_equipe` | Tous les niveaux | Idem technicien + documents de maintenance lourde ou de sécurité |

Le niveau d'accès de chaque document est une **simulation pédagogique**, documentée dans `corpus/corpus.csv`. Le filtrage est appliqué **côté serveur** lors de la recherche : un passage non autorisé n'est jamais transmis au LLM.

## 4. Corpus documentaire (état à la fin de la phase 0)

| Indicateur | Valeur |
|---|---|
| Documents (hors document de test) | 31 |
| Familles d'équipements | Pompes centrifuges (16), compresseurs d'air (15) |
| Pages | 653 |
| Images détectées (occurrences) | 883 |
| PDF nécessitant un OCR | 0 (détection automatique : moins de 50 caractères sur plus de la moitié des pages) |
| Langues | Français et anglais |
| Document de test | « Attention Is All You Need » (recommandé par l'enseignant pour valider le pipeline) |

**Sources et droits.** Deux catégories, tracées dans la colonne `licence` :

- publications du Département de l'Énergie des États-Unis (guides et fiches pratiques), **domaine public** ;
- notices constructeur (Grundfos, KSB, Wilo et autres) **en diffusion publique**, téléchargées depuis le site du constructeur ou d'un distributeur.

Les PDF **ne sont pas versionnés** dans Git. Le fichier `corpus/corpus.csv` conserve pour chaque document son identifiant, sa famille, sa version, sa langue, son URL source, sa licence et son niveau d'accès. Le script `scripts/download_corpus.py` reconstruit le corpus, et `scripts/check_corpus.py` en contrôle la cohérence (valeurs autorisées, fichiers présents, doublons par empreinte SHA-256, statistiques).

**Particularité identifiée.** Certaines notices constructeur sont **multilingues** (une vingtaine de langues à la suite). L'ingestion détectera la langue de chaque page et ne conservera que le français et l'anglais.

## 5. Architecture

### 5.1 Vue d'ensemble (cible V4)

```mermaid
flowchart TB
    subgraph Clients
        UI[Streamlit]
        BOT[Bot Telegram]
    end
    API[FastAPI<br/>authentification, rôles, limites d'appels]
    subgraph Orchestration
        G[Graphe LangGraph<br/>état persistant PostgresSaver]
    end
    subgraph Outils
        RT[RAG texte<br/>BGE-M3 + reranker]
        IMG[Analyse d'image<br/>VLM + encodeur CLIP multilingue]
        MCPC[Client MCP]
        APP[Nœud d'approbation<br/>interruption humaine]
    end
    VDB[(PostgreSQL + pgvector<br/>passages, figures, métadonnées)]
    MCPS[Serveur MCP<br/>historique, tickets simulés]
    LLM[Qwen via Ollama]

    UI --> API
    BOT --> API
    API --> G
    G --> RT & IMG & MCPC & APP
    RT --> VDB
    IMG --> VDB
    MCPC --> MCPS
    APP -->|jeton d'approbation| MCPS
    G --> LLM
```

### 5.2 Flux d'indexation (hors ligne)

1. **Extraction** page par page avec PyMuPDF : texte, blocs positionnés, tableaux (convertis en Markdown), images ; OCR local si la page est scannée.
2. **Nettoyage** : en-têtes et pieds de page répétés, filtrage des langues.
3. **Structuration** en `Document` / `TextNode` LlamaIndex.
4. **Découpage** en passages d'environ 400 à 600 tokens avec chevauchement, sans couper les tableaux.
5. **Métadonnées** par passage : `doc_id`, page, section, version, famille, équipement, niveau d'accès, type (texte, tableau, figure), empreinte du contenu (ré-ingestion idempotente).
6. **Embeddings** BGE-M3 (1024 dimensions) et stockage dans pgvector.
7. *(V2)* Description des figures par le VLM et vecteurs image CLIP, stockés dans une table séparée (dimension différente).

### 5.3 Flux de question-réponse

1. Le client envoie la question (et éventuellement une photo) à FastAPI, qui identifie l'utilisateur et son rôle.
2. La recherche vectorielle est **filtrée par niveau d'accès**. *(V2)* Les résultats texte, tableaux et figures sont fusionnés puis reclassés par le reranker.
3. Le LLM répond **uniquement à partir du contexte** et cite ses sources. À défaut de contexte suffisant, il l'indique ou demande une clarification.
4. *(V3)* Le graphe peut consulter l'historique via MCP, rédiger un brouillon de ticket et s'interrompre pour approbation.

### 5.4 Sécurité de la création de ticket (V3)

- Le LLM n'a accès qu'aux outils MCP **en lecture**. `create_ticket` est appelé par un nœud déterministe, après approbation.
- L'approbation produit un **jeton signé (HMAC)** lié au hash exact du contenu du ticket, à l'utilisateur et à une date d'expiration. Le serveur MCP refuse un jeton absent, expiré, déjà utilisé ou ne correspondant pas au contenu. Le LLM ne détient jamais de jeton valide.
- Un jeton est à usage unique, ce qui rend la création **idempotente** (pas de doublon).

## 6. Choix technologiques

| Composant | Choix | Justification |
|---|---|---|
| Langage, dépendances | Python 3.11, uv (`uv.lock`) | Environnement reproductible |
| Extraction PDF | PyMuPDF, OCR local (Tesseract ou RapidOCR) | Recommandé par la feuille de route ; rapide ; accès aux images, dessins et tableaux |
| Structuration | LlamaIndex (nodes) | Exigé par le cahier des charges de la partie I |
| Embeddings texte | BGE-M3 (1024 dim.), via Ollama | Multilingue (questions en français, documents en anglais), long contexte ; validé par le test de fumée |
| Base vectorielle | PostgreSQL 16 + pgvector (Docker) | Une seule base pour vecteurs, état LangGraph, utilisateurs et tickets. Qdrant reste activable (voir §10) |
| LLM | Qwen 2.5 Instruct via Ollama (3B en développement) | Open source, exécution locale, appel d'outils |
| VLM (V2) | Qwen2.5-VL | Poids ouverts, recommandé par la feuille de route |
| Recherche texte-image (V2) | Encodeur CLIP multilingue (sentence-transformers) | Requêtes en français sur des images |
| Reranker (V2) | Cross-encoder multilingue, adapté par fine-tuning | Comparaison sans, initial, adapté (nDCG@5, MRR@10) |
| Orchestration | LangChain (V1–V2), LangGraph (V3+) | Agent puis graphe d'états avec interruption humaine |
| Outils externes | MCP (FastMCP, langchain-mcp-adapters) | Exigé par la feuille de route |
| Backend, interface | FastAPI, Streamlit | Le backend est unique : Streamlit et le bot en sont des clients |
| Messagerie (V4) | Telegram (aiogram) | Envoi de photos et boutons d'approbation natifs |
| Configuration | pydantic-settings, fichier `.env` | Secrets hors du dépôt |
| Qualité | pytest, ruff | Tests automatisés à chaque jalon |

## 7. Environnement d'exécution

| Élément | Constat |
|---|---|
| Poste | Windows, 12 cœurs logiques, environ 16 Go de RAM |
| GPU | NVIDIA RTX 3050 Laptop, 4 Go de VRAM (pilote réparé le 25/11/2026) : Qwen 3B et BGE-M3 tiennent entièrement sur la carte |
| Conteneurs | Docker Desktop (WSL2) : PostgreSQL + pgvector |
| Modèles | Ollama natif sous Windows : `bge-m3`, `qwen2.5:3b-instruct` |
| Test de fumée (`scripts/smoke_test.py`) | Chaîne embedding → insertion → recherche → génération validée. Question en français, passage anglais retrouvé en tête (distance cosinus 0,181 contre 0,64 et 0,67). Génération : 57 s au premier appel, chargement du modèle compris |

Conséquences (mise à jour V1) : la génération passe de 88 s sur processeur à 7 à 20 s sur GPU (2,5 à 7 s en mode dépannage). Le VLM 7B ne tiendra pas dans 4 Go : les traitements lourds et ponctuels (description des figures du corpus par le VLM, fine-tuning du reranker) seront exécutés sur un GPU distant gratuit (Google Colab ou Kaggle), et leurs résultats importés. Les latences seront mesurées et rapportées comme résultats observés.

## 8. Planning et livrables

| Étape | Période | Livrables |
|---|---|---|
| Phase 0 — Mise en place | Semaine 1, jours 1–2 | Dépôt et structure, infrastructure Docker, corpus, présente note |
| 1 — RAG textuel (V1) | Semaine 1 | L1.1 note de cadrage, L1.2 ingestion, L1.3 index et métadonnées, L1.4 API et chaîne RAG, L1.5 Streamlit, L1.6 tests documentaires et d'accès |
| 2 — Multimodal et fine-tuning (V2) | Semaines 2–3 | L2.1 module VLM, L2.2 RAG multimodal, L2.3 jeu de données, L2.4 reranker adapté, L2.5 rapport des métriques, L2.6 application V2 |
| 3 — Agentique et MCP (V3) | Semaine 4 | L3.1 workflow LangGraph, L3.2 serveur MCP, L3.3 client MCP, L3.4 brouillons de tickets, L3.5 approbation et contrôles d'accès, L3.6 démonstration |
| 4 — Bot, sécurité, déploiement (V4) | Semaines 5–6 | L4.1 bot, L4.2 identités, L4.3 Docker Compose et guide, L4.4 tests de sécurité, L4.5 évaluation, L4.6 documentation, L4.7 soutenance |

Chaque version est marquée par un tag Git (`v1.0` à `v4.0`) et accompagnée d'un README, d'une procédure d'exécution, de tests et d'une démonstration.

## 9. Risques et mesures

| Risque | Impact | Mesure |
|---|---|---|
| Absence de GPU, latence élevée | Démonstrations lentes, VLM coûteux | Modèles 3B en développement ; prétraitement des figures sur Colab/Kaggle ; mise en cache des descriptions ; latences mesurées et documentées |
| Connexion réseau instable | Téléchargements et `git push` interrompus | Scripts avec reprise et nouvelles tentatives ; travail local puis synchronisation |
| Notices multilingues | Passages hors langue dans les résultats | Détection de langue par page à l'ingestion |
| Schémas vectoriels non détectés comme images | Figures manquantes en V2 | Détection des zones de dessin et rendu en image |
| Appel d'outils peu fiable avec un petit LLM | Agent qui n'utilise pas les bons outils | Graphe LangGraph déterministe pour les étapes critiques ; mode de repli |
| Injection de prompt via un document | Action non souhaitée | Documents traités comme non fiables ; outils d'écriture hors de portée du LLM ; jeton d'approbation vérifié côté serveur ; tests dédiés |
| Fuite de documents non autorisés | Non-respect des droits | Filtrage côté serveur avant l'appel au LLM ; tests d'accès |
| Droits sur les documents | Problème juridique | Sources publiques uniquement, licence tracée, PDF non redistribués |

## 10. Points ouverts

1. **Base vectorielle.** Le cahier des charges de la partie I impose PGVector ; la feuille de route mentionne Qdrant (L1.3). Le choix retenu est PGVector, Qdrant étant prévu dans `docker-compose.yml` et activable par la variable `VECTOR_BACKEND`. À confirmer avec l'encadrant.
2. **Niveaux d'accès du corpus.** La répartition initiale est validée pour la V1 : 22 documents `public`, 8 `technicien` et 2 `chef_equipe`. Elle pourra être ajustée ultérieurement si l'évaluation des contrôles d'accès le justifie.
3. **Taille des modèles.** Le passage au LLM 7B sera décidé après mesure des latences à chaud.

## 11. Évolutions de l'architecture pendant l'étape 1

- **Lecture géométrique des tableaux de dépannage** (`ingestion/incidents.py`) : les matrices « symptômes × causes » sont relues à partir de la position des mots, puis transformées en un morceau `incident` par symptôme.
- **Chaîne RAG à deux modes** (`rag/service.py`) : en mode *dépannage*, les symptômes sont choisis par similarité BGE-M3 et le code restitue causes et remèdes mot pour mot ; en mode *génération*, Qwen rédige une réponse dont les citations sont vérifiées, réparées si l'erreur est sans ambiguïté, ou masquées.
- **Dossier `rag/`** au lieu de `agent/` pour la chaîne V1 ; `agent/` reste réservé au graphe LangGraph de l'étape 3.
- Résultats et limites : `docs/rapport_tests_v1.md`.

## Historique du document

| Version | Date | Modification |
|---|---|---|
| 0.1 | 27/10/2026 | Création initiale de la note de cadrage |
| 0.2 | 04/11/2026 | Finalisation du corpus et clôture de la phase 0 |
| 1.0 | 25/11/2026 | GPU, évolutions de l'architecture de l'étape 1, renvoi au rapport de tests |
