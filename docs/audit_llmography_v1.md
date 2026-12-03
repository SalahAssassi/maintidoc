# Audit LLMography du projet MaintiDoc — Étape 1

| | |
|---|---|
| Objet audité | Production de l'Étape 1 de MaintiDoc (V1, tag `v1.0`) |
| Cadre | *LLMography: Transforming Human-AI Conversations into Traceability, Oversight, and Auditability Indicators* (M. Bousmah, arXiv:2606.29437, 2026) |
| Période | 23 octobre – 28 novembre 2026 |
| Réalisé par | Claude (assistant IA ayant lui-même participé au projet), à la demande de l'étudiant |
| Date | 28 novembre 2026 |

> LLMography « ne juge pas si l'IA a été utilisée ; il explique comment elle l'a été ». Les scores ci-dessous sont des **estimations argumentées** (le cadre ne définit pas de formules), pas des preuves d'autorat ni de qualité.

---

## 1. Vue d'ensemble de la trace

| Élément | Valeur |
|---|---|
| Type de travail | Projet logiciel académique (RAG documentaire), code + documentation + évaluation |
| Assistants IA | **Claude** (cadrage, phase 0, puis T1.4 à T1.6) et **ChatGPT** (T1.1 à T1.3, début de T1.4) |
| Traces disponibles | Conversation Claude complète (commandes, sorties de terminal, captures) ; résumé de passation rédigé avec ChatGPT ; historique Git (≈ 17 commits, tags `v0.1`, `v0.2`, `v1.0`) |
| Traces manquantes | Conversation ChatGPT complète ; modifications faites hors conversation |
| Nombre de tours | Plus de 80 tours utilisateur dans la conversation Claude ; nombre inconnu côté ChatGPT |

### Chronologie

| Période | Assistant | Travail |
|---|---|---|
| 23–24 oct. | Claude | Analyse du cahier des charges, architecture, choix des technologies |
| 26–27 oct. | Claude | Phase 0 : dépôt Git, Docker + pgvector, Ollama, corpus de 31 documents, note de cadrage |
| 4–25 nov. | ChatGPT | T1.1 extraction, T1.2 découpage, T1.3 index pgvector, début de la chaîne RAG |
| 25 nov. | Claude | Débogage de T1.4, lecture géométrique des tableaux, mode dépannage, API FastAPI, Streamlit, jeu de 38 questions, évaluation, rapport, tag `v1.0` |

## 2. Résumé de l'interaction

L'interaction suit un schéma **itératif et instrumenté** : l'assistant propose une étape (code + commandes), l'étudiant l'exécute sur sa machine et renvoie la sortie brute (terminal, captures, fichiers), puis l'assistant interprète le résultat et corrige. Une partie de la phase finale (25 novembre) s'est faite avec un **accès direct de l'assistant au dossier du projet** : lecture des PDF et du code, écriture de fichiers, l'étudiant gardant l'exécution, les commits et les pushs.

## 3. Tableau des indicateurs (estimations)

Échelle du cadre : 0–20 très faible · 21–40 faible · 41–60 moyen · 61–80 bon · 81–100 fort.

| Indicateur | Estimation | Justification |
|---|---|---|
| **Qualité des prompts** | **62 / 100 — bon (limite basse)** | Contexte très riche fourni par des documents (cahier des charges, feuille de route, support de cours), des sorties de terminal et des captures. Formulation en revanche brève et peu spécifiée (« continue », « donne-moi la commande ») : l'intention est souvent laissée à l'assistant. |
| **Direction humaine** | **55 / 100 — moyen** | L'étudiant a fixé le cadre : thème maintenance, familles d'équipements, rythme, priorités (« finir l'étape 1 aujourd'hui »), préparation du contrôle, changement d'assistant. L'architecture, les choix techniques détaillés et la plupart des corrections ont été proposés par l'IA. |
| **Initiative humaine** | **50 / 100 — moyen** | Initiatives notables : signaler le GPU RTX 3050 (qui a changé la latence de 88 s à environ 7 s), proposer l'accès direct aux PDF, organiser la passation entre assistants, faire auditer le projet. La plupart des idées techniques viennent de l'IA. |
| **Dépendance à l'IA** | **Très élevée** | Presque tout le code (ingestion, recherche, RAG, API, interface, tests, évaluation) et la documentation (note de cadrage, README, rapport de tests) ont été rédigés par les assistants. |
| **Supervision humaine** | **60 / 100 — moyen à bon** | Chaque étape a été **exécutée et validée par l'étudiant sur des données réelles**, avec renvoi des sorties. La relecture du code ligne à ligne et la vérification des pages attendues dans les PDF restent partielles (`verifie_humain: false` sur les 38 questions). |
| **Auditabilité** | **78 / 100 — bon** | Trace très riche : commandes, sorties, erreurs, corrections, mesures chiffrées, prompts versionnés (`prompts/rag_v1` à `v3`, `symptomes_v1`/`v2`), commits atomiques et rapport de tests. Le cadre note que les journaux de commandes et les modifications progressives augmentent l'auditabilité. Pénalité : trace ChatGPT absente, et écritures directes de fichiers par l'assistant. |
| **Traçabilité du résultat final** | **70 / 100 — bon** | Chaque livrable correspond à un commit et à une étape de conversation identifiable. Mais les commits ne mentionnent pas la part de l'IA (pas de ligne `Co-authored-by`), et rien dans le dépôt ne dit quel assistant a produit quel fichier. |
| **Risque vie privée** | **Faible à modéré** | Aucun secret réel partagé : `.env` jamais transmis, seules des clés de démonstration figurent dans `.env.example`. L'accès accordé au dossier du projet était limité à ce dossier. Une capture d'écran de Classroom a été partagée. |

## 4. Répartition humain / IA par composant

| Composant | Proposé par | Rédigé par | Exécuté et validé par |
|---|---|---|---|
| Cadrage, architecture, choix techniques | IA (Claude) | IA | Étudiant (accepté, discuté) |
| Choix du thème et des familles d'équipements | **Étudiant** | — | Étudiant |
| Dépôt Git, Docker, Ollama | IA | IA (commandes) | **Étudiant** |
| Corpus (sources, CSV, scripts) | IA | IA | **Étudiant** (téléchargements, correction des fichiers inversés) |
| Extraction, découpage, index (T1.1–T1.3) | IA (ChatGPT) | IA | **Étudiant** |
| Lecture géométrique des tableaux | IA (Claude) | IA | IA (contrôle des 29 lignes sur l'image du PDF) puis **étudiant** (réindexation) |
| Chaîne RAG, mode dépannage, garde-fous | IA | IA | **Étudiant** (tests réels sur GPU) |
| API, interface, tests, scripts d'évaluation | IA | IA | **Étudiant** (exécution, capture de l'interface) |
| Jeu de 38 questions | IA, à partir des passages indexés | IA | Vérification humaine **à faire** |
| Rapport, note de cadrage, README | IA | IA | Étudiant (relecture à confirmer) |
| Diagnostic du GPU, poussées Git, tag `v1.0` | Mixte | IA (commandes) | **Étudiant** |

## 5. Points forts

1. **Vérification empirique systématique** : aucune étape n'a été considérée comme faite sans sortie réelle. Cela a permis de détecter de vraies erreurs de l'IA : un fichier écrasé, des boucles de répétition, des citations inventées, et une sélection de symptômes par le LLM peu fiable, remplacée après une mesure (5/6 contre des échecs répétés).
2. **Décisions argumentées par des mesures** : choix de BGE-M3 pour la sélection, `num_ctx`, comparaison des prompts v1 à v3. Ces mesures sont consignées dans le rapport.
3. **Versionnement de qualité** : commits fréquents et descriptifs, prompts versionnés, tags par étape. L'historique Git est lui-même une trace d'audit.
4. **Honnêteté du rapport** : limites et échecs documentés (documents jumeaux, faux refus, tableau P003 non reconstruit, juge identique au générateur).

## 6. Faiblesses et risques

1. **Dépendance très élevée pour le code et la documentation.** Le risque principal, pour un contrôle oral, est de ne pas pouvoir **expliquer ou modifier seul** des parties du code (lecture géométrique, sélection par similarité, authentification).
2. **Attribution absente dans le dépôt** : rien n'indique la part de l'IA. Or le professeur prend en compte l'historique des commits.
3. **Trace incomplète** : la conversation ChatGPT (T1.1–T1.3) n'est pas archivée dans le projet.
4. **Vérification humaine du jeu d'évaluation non faite** : les questions et les pages attendues ont été produites par l'IA, ce qui peut favoriser artificiellement les scores.
5. **Écritures directes de fichiers par l'assistant** : efficaces, mais elles réduisent le contact de l'étudiant avec le code ; les modifications n'ont été vues qu'à travers leurs effets.

## 7. Interprétation d'audit

La trace montre une **co-production** où l'étudiant joue surtout les rôles de **pilote** (périmètre, rythme, priorités), d'**opérateur** (exécution, environnement, Git) et de **contrôleur par l'expérience** (validation sur données réelles). La **conception technique et la rédaction** reviennent majoritairement aux assistants. L'auditabilité est bonne grâce aux journaux de commandes et à l'historique Git ; la traçabilité serait forte si l'attribution était explicite.

## 8. Limites de cet audit

- **Conflit d'intérêt** : l'auditeur (Claude) a lui-même produit une grande partie du travail audité, comme l'auteur du cadre lorsqu'il l'applique à lui-même.
- **Trace partielle** : la conversation ChatGPT et le travail hors conversation ne sont pas visibles, ce qui peut **sous-estimer** la contribution humaine (lecture du code, recherches personnelles, cours).
- **Scores estimés**, sans formule ni second annotateur ; ils ne prouvent ni l'autorat ni la justesse du code.
- Le cadre lui-même n'a pas encore été validé (19 rapports étudiants, pas de vérité terrain), selon son auteur.

## 9. Étiquette LLMography recommandée

**C — l'humain et l'IA co-produisent**, avec une **tendance D (l'IA domine la production) pour le code et la documentation**.

L'étiquette B (l'IA assiste, l'humain dirige) n'est pas retenue : la direction technique a majoritairement été proposée par l'IA. L'étiquette E (traçabilité insuffisante) n'est pas retenue non plus : la trace et l'historique Git sont riches.

## 10. Recommandations (pour passer vers B et renforcer la traçabilité)

| Action | Indicateur amélioré |
|---|---|
| Ajouter une section « Usage de l'IA générative » au rapport : outils, périodes, rôle de chacun, ce que l'étudiant a décidé et vérifié | Traçabilité, transparence |
| Archiver dans `docs/` les exports des conversations (Claude et ChatGPT), ou leurs liens de partage | Auditabilité |
| Ajouter `Co-authored-by` (ou une mention dans le message) aux commits produits avec une IA, à partir de maintenant | Traçabilité |
| Vérifier soi-même une dizaine de questions du jeu d'évaluation dans les PDF, et passer `verifie_humain` à `true` | Supervision humaine |
| Relire et commenter soi-même 3 modules clés (`incidents.py`, `rag/service.py`, `api/auth.py`), et pouvoir les expliquer à l'oral | Direction et supervision humaines, préparation à l'entretien |
| Pour l'Étape 2, proposer soi-même les choix (modèle VLM, stratégie de reranking) avant de demander à l'IA, et noter qui a décidé quoi | Initiative et direction humaines |
