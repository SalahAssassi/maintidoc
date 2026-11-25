# MaintiDoc — Rapport de tests documentaires et d'accès (L1.6, V1)

| | |
|---|---|
| Projet | MaintiDoc — Étape 1 : socle documentaire et RAG textuel |
| Auteur | Salah Eddine El Assassi — 5IIR, groupe G1, site CFC (EMSI) |
| Encadrant | Pr. Mohamed Youssfi |
| Date des mesures | 25 novembre 2026 |
| Fichiers | `eval/questions_v1.jsonl`, `eval/eval_retrieval.py`, `eval/eval_answers.py`, `tests/test_api.py`, résultats bruts dans `eval/results/` |

Les chiffres ci-dessous sont des **résultats observés** sur ce corpus et cette machine, pas des garanties.

---

## 1. Environnement de test

| Élément | Valeur |
|---|---|
| Poste | Windows, 12 cœurs logiques, GPU NVIDIA RTX 3050 Laptop (4 Go de VRAM) |
| Base | PostgreSQL 16 + pgvector (Docker), index HNSW, distance cosinus |
| Embeddings | BGE-M3 (1024 dimensions) via Ollama |
| LLM | Qwen2.5 3B Instruct via Ollama, entièrement sur GPU (`ollama ps` : 100 % GPU), `num_ctx=8192` |
| Corpus | 32 documents (31 + document de test), **1 626 morceaux** dont 11 morceaux « incident » |
| Niveaux d'accès | `public`, `technicien`, `chef_equipe` |

## 2. Jeu de questions

**38 questions** (`eval/questions_v1.jsonl`), rédigées en français à partir du texte réellement indexé ; chaque page attendue a été contrôlée automatiquement comme présente dans l'index.

| Type | Nombre | Objet |
|---|---|---|
| `incident` | 5 | Tableau de dépannage de la notice KSB Etanorm FXV (P008) |
| `fait` | 27 | Informations précises réparties sur 14 documents (FR et EN) |
| `acces` | 2 | Un rôle ne doit pas recevoir un document de niveau supérieur |
| `hors_corpus` | 4 | Questions sans réponse dans la documentation |

Limite assumée : les questions ont été écrites par l'auteur à partir des passages, ce qui favorise la recherche (vocabulaire proche) ; la vérification humaine dans les PDF est partielle (`verifie_humain: false`).

---

## 3. Recherche documentaire (`eval_retrieval.py`)

Recherche sur tout le corpus, avec le rôle de chaque question, 10 résultats.

| Métrique | Résultat |
|---|---|
| Questions évaluées | 32 (incidents + faits) |
| **Hit@1** | **0,56** |
| **Hit@5** | **0,84** (27/32) |
| **MRR@10** | **0,68** |
| Hit@5 sur les questions d'incident | **1,00** (5/5, dont 4 au 1er rang) |
| Fuites d'accès (tests `acces`) | **0 / 2** |
| Latence moyenne de recherche | **0,22 s** |
| Distance du meilleur résultat : questions du corpus / hors corpus | 0,346 / 0,466 |

### Analyse

- **Dépannage** : les 5 questions d'incident trouvent le tableau reconstruit (morceaux `incident`) dans le top 5. Sans la lecture géométrique du tableau, la section Incidents n'arrivait qu'au **13e rang** sur une question vague (voir §6).
- **Documents jumeaux** : les notices KSB Etanorm RX (P003) et Etanorm FXV (P008) partagent presque tout leur texte, page pour page. Plusieurs questions sur la FXV ramènent d'abord la page identique de la RX (q03, q07, q08, q10) ; la bonne page de P008 arrive alors 2e. Même cas pour les notices Grundfos SB/SBA, présentes deux fois (P002 en `technicien`, P011 en `chef_equipe`).
- **Échecs (5/32 hors du top 5)** :
  - q12 (nettoyage de la crépine) et q14 (« SBA 3-45 : 20 m ») : la recherche vectorielle seule est faible sur les **références de modèle et les valeurs chiffrées** ; une recherche hybride (mots-clés + vecteurs) est la réponse classique.
  - q22 (garniture mécanique ou tresse) : la recherche renvoie la page voisine (P001 p.24) du passage attendu (p.25), qui traite du même sujet ; échec d'annotation plus que de recherche.
  - q33 (EPI pour Wilo Port 800, rôle chef d'équipe) : P016 est bien trouvé, mais aux pages 10 et 6 et non à la page 14 annotée ; l'annotation est à vérifier dans le PDF.
  - q07 (déclaration de non-nocivité) : 8e rang, la notion est répartie sur plusieurs pages (glossaire, stockage, annexe).
- **Hors corpus** : la distance moyenne est plus élevée (0,466 contre 0,346) mais **les distributions se chevauchent** (q35 « prix d'une pompe Etanorm » : 0,331). Un simple seuil de distance ne suffit pas à détecter une question hors corpus ; c'est le LLM qui refuse (voir §5).

## 4. Contrôle d'accès

| Vérification | Résultat |
|---|---|
| Recherche : un technicien interroge un document `chef_equipe` (P016) | aucun résultat P016 ✅ |
| Recherche : un visiteur `public` interroge la notice P008 (`technicien`) | aucun résultat P008 ni P003 ✅ |
| API sans clé ou avec une clé invalide (`/ask`, `/documents`) | **401** ✅ |
| `/documents` pour chacun des 3 rôles | exactement les niveaux autorisés ✅ |
| Le client envoie `"role": "chef_equipe"` avec une clé `public` | ignoré, rôle `public` appliqué ✅ |
| Entrées invalides (question vide, `top_k` hors bornes, `doc_id` mal formé) | **422** ✅ |

`uv run pytest -v` : **13 tests réussis** (`tests/test_api.py`, base et LLM remplacés par des doublures). Le filtrage est appliqué dans la requête SQL (`niveau_acces = ANY(niveaux autorisés)`) : un passage non autorisé n'est jamais transmis au LLM.

## 5. Réponses complètes (`eval_answers.py --limite 12 --juge`)

Échantillon : 3 incidents, 6 faits, 3 hors corpus.

| Métrique | Résultat |
|---|---|
| Mode dépannage / génération | 2 / 10 |
| Réponses du corpus avec au moins une citation valide | 6 / 9 |
| Réponses contenant une citation inventée (masquée `[source non vérifiée]`) | 3 |
| **Refus correct des questions hors corpus** | **3 / 3** |
| Groundedness moyenne (LLM-as-a-judge, 1 à 5) | 3,88 |
| Durée moyenne | 14,6 s (dépannage : 2,6 à 7,2 s ; génération : 15 à 21 s) |

### Analyse

- **Mode dépannage** (q01, q02) : groundedness **5/5**, toutes les causes et tous les remèdes du tableau, recopiés mot pour mot avec la bonne page. C'est le mode le plus fiable, car le LLM ne réécrit rien.
- **Mode génération** :
  - réponses justes et citées sur q07, q09, q11 ;
  - **faux refus** sur q06 (stockage) alors que la recherche avait trouvé le bon passage au 1er rang, et refus sur q08 : le modèle 3B est trop prudent ;
  - citations corrompues ou fantaisistes (`[Danger]`, `[Ligne 41 à Ligne 50]`) : détectées et masquées, jamais présentées comme des sources ;
  - q03 est passée en génération : la question ramène d'abord la page Incidents de la **RX (P003)**, dont le tableau n'a pas été reconstruit (voir limites).
- **Juge** : le juge est le même Qwen 3B que le générateur ; sa note est une indication, à confirmer par une relecture humaine.

---

## 6. Mesures de mise au point (pendant le développement)

### Question de référence : « La pompe ne débite pas ou fait du bruit : quelles causes et quels remèdes ? »

| Étape | Causes retrouvées | Citations | Durée |
|---|---|---|---|
| Première chaîne RAG (processeur) | 2, dont une mal appariée | aucune | 88 s |
| Passage sur GPU, prompt v1 | partielles, symptômes mal lus | 1 valide | 17 s |
| Tableau relu par géométrie + mode dépannage | **11 / 11** | toutes valides (p.50, p.51) | **6,9 s** |

### Causes identifiées et corrections

| Problème observé | Cause | Correction |
|---|---|---|
| Règles du prompt ignorées | Contexte Ollama par défaut (4 096 tokens) : le début du prompt était tronqué | `num_ctx=8192`, consignes placées après les extraits |
| Associations cause/remède inventées | Tableau en matrice (lettres + croix) aplati par l'extraction | Lecture géométrique (`ingestion/incidents.py`) : 29 lignes reconstruites et vérifiées |
| Section Incidents au 13e rang | Matrice illisible | Morceaux `incident` par symptôme → top 5 |
| Morceaux incident remontant sur toute question | En-tête répétant le nom de l'équipement | En-tête réduit au symptôme |
| Boucles de répétition (800 lignes) | Petit modèle sans pénalité ni plafond | `repeat_penalty`, `num_predict`, déduplication |

### Choix du symptôme : LLM ou similarité ?

`scripts/diag_symptomes.py`, 6 questions formulées avec d'autres mots que la notice :

| Méthode | Bon symptôme en tête | Bon symptôme dans les 2 premiers |
|---|---|---|
| Qwen 3B (réponse par numéros, 3 versions de prompt) | échecs répétés (« 0 », symptômes faux) | — |
| **Similarité BGE-M3** (question ↔ nom du symptôme) | **5 / 6** | **6 / 6** |

Décision : sélection par similarité, avec une marge de 0,03 (au plus 3 symptômes).

---

## 7. Limites identifiées

1. **Un seul format de tableau de dépannage reconnu** : la matrice KSB de P008. Le tableau équivalent de P003 (Etanorm RX) n'a pas été détecté, et les tableaux de dépannage Grundfos et Wilo ont d'autres formes.
2. **Documents jumeaux** (P003/P008, P002/P011) : ils dupliquent les résultats et brouillent les rangs.
3. **Références et valeurs chiffrées** mal servies par la recherche vectorielle seule (q12, q14).
4. **Mode génération avec un modèle 3B** : faux refus, citations corrompues, reformulations parfois infidèles (ex. « mise en service » au lieu de « mise hors service », observé pendant la mise au point). Les citations sont vérifiées, mais pas la fidélité de chaque phrase.
5. **C015** (notice compresseur) : texte extrait illisible (problème d'encodage de police dans le PDF), document non exploitable en l'état.
6. **Évaluation** : questions écrites par l'auteur, vérification humaine partielle, juge identique au générateur.

## 8. Actions prévues

| Limite | Action | Étape |
|---|---|---|
| 1 | Étendre la lecture des tableaux de dépannage (P003, formats Grundfos/Wilo) | V1.1 / V2 |
| 2, 3 | Recherche hybride (mots-clés + vecteurs) et **reranker** fusionnant les résultats | V2 (prévu par la feuille de route) |
| 2 | Dédoublonnage des contenus identiques entre documents | V2 |
| 4 | Comparer Qwen 3B et 7B (qualité / latence), sorties structurées Pydantic | V2 |
| 4 | Évaluation de la fidélité phrase par phrase | V2 |
| 5 | OCR des pages illisibles | V2 |
| 6 | Relecture humaine des 38 questions, extension à environ 150 scénarios | V4 |

## 9. Reproduire les mesures

```powershell
docker compose up -d                      # PostgreSQL + pgvector
uv run pytest -v                          # 13 tests API
uv run python -m eval.eval_retrieval      # recherche : Hit@k, MRR, accès
uv run python -m eval.eval_answers --limite 12 --juge   # réponses complètes
uv run python -m scripts.diag_symptomes   # choix du symptôme par similarité
```
