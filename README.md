# LinguaRAG

Assistant documentaire **arabe – français – anglais** sur la santé publique. On pose une
question dans l'une des trois langues, et l'assistant répond **à partir de publications de
l'OMS** (disponibles en arabe, en français et en anglais) en **citant le document et la page
ou la section**. Il rapporte ce que disent les documents et **ne donne pas de conseil
médical**.

Le projet est réalisé à trois, avec **une tranche par langue de question**. Chaque tranche
construit un pipeline RAG complet (ingestion, recherche, génération avec citations,
évaluation, fine-tuning), puis l'expose avec trois outils communs via un serveur MCP.

## Sommaire
1. [Les trois tranches](#1-les-trois-tranches)
2. [Principe commun](#2-principe-commun)
3. [Corpus](#3-corpus)
4. [Résultats](#4-résultats)
5. [Modèles et Hugging Face](#5-modèles-et-hugging-face)
6. [Structure du dépôt](#6-structure-du-dépôt)
7. [Installation](#7-installation)
8. [Utilisation](#8-utilisation)
9. [Serveur MCP](#9-serveur-mcp)
10. [Évaluation commune](#10-évaluation-commune)
11. [Reproductibilité](#11-reproductibilité)
12. [Limites](#12-limites)
13. [Équipe](#13-équipe)

---

## 1. Les trois tranches

| | `ar/` | `fr/` | `en/` |
|---|---|---|---|
| Langue des questions | arabe | français (anglais accepté) | anglais |
| Recherche | dense | **hybride** BM25 + dense, puis reranking | dense, deux découpages (page, section) |
| Encodeur de base | `intfloat/multilingual-e5-base` | e5 | `BAAI/bge-m3` |
| Fine-tuning | e5 réentraîné sur des paires question arabe → passage | e5 fine-tuné | LoRA avec négatifs difficiles |
| Reranker | option non utilisée | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | non |
| Base vectorielle | Qdrant (serveur) : `docs_ar`, `docs_ar_e5ft` | Qdrant (mode local) : `docs_fr`, `docs_fr_ft` | Qdrant (serveur) : `docs_en` |
| Génération | Groq, `openai/gpt-oss-120b` | Groq, `openai/gpt-oss-120b` | Groq (modèle réglé dans `configs/config.yaml`) |
| README détaillé | [`ar/README.md`](ar/README.md) | [`fr/README.md`](fr/README.md) | [`en/README.md`](en/README.md) |

## 2. Principe commun

```
PDF de l'OMS (data/)
   |  ingestion : lecture, langue, normalisation, découpage (~500 caractères, chevauchement 50)
   v
passages  (document, langue, page ou section, texte)
   |  indexation : embeddings + Qdrant
   v
recherche  (dense ou hybride, filtre de langue optionnel, reranking selon la tranche)
   |  génération : LLM (Groq) qui répond uniquement à partir des passages
   v
réponse + citations (document, page)   <--  serveur MCP (3 outils)
```

Points communs à toutes les tranches :
- les réponses ne s'appuient que sur les passages retrouvés et citent leurs sources ;
- si l'information manque, l'assistant doit le dire plutôt que deviner ;
- la recherche peut être **filtrée par langue de document**, ou **translingue** (question
  dans une langue, réponse dans un document d'une autre langue) ;
- l'évaluation utilise les mêmes métriques (Recall@5, Recall@10, MRR) et le même format de
  résultats (`results.json`, voir `contract/`).

## 3. Corpus

17 documents publics de l'OMS (santé publique), en arabe, français et anglais : alcool,
diabète, alimentation saine, hypertension, maladies non transmissibles, obésité et
surpoids, activité physique, réduction du sel, tabac, tuberculose.

- La liste exacte et les empreintes SHA-256 sont dans `contract/corpus.csv`.
- Les PDF **ne sont pas dans le dépôt** (partagés en privé) : à placer dans `data/`.
- Certains documents existent en plusieurs langues (utiles aux questions « même langue »),
  d'autres dans une seule langue (utiles aux questions **translingues**).

## 4. Résultats

Chaque tranche évalue 20 questions : au moins 8 translingues, le reste en « même langue ».
Les valeurs sont `Recall@5 / Recall@10 / MRR`.

| Tranche | Configuration | Ensemble | Translingue |
|---|---|---|---|
| `ar/` | base | 0,75 / 0,80 / 0,64 | 0,38 / 0,50 / 0,17 |
| `ar/` | fine-tuné | 0,80 / 0,95 / 0,75 | 0,75 / 0,88 / 0,76 |
| `fr/` | hybride (e5 fine-tuné) | 0,80 / 1,00 / 0,495 | 0,625 / 1,00 / 0,418 |
| `fr/` | hybride + reranker | 0,90 / 0,95 / 0,682 | 1,00 / 1,00 / 0,823 |
| `en/` | jeu principal, section, niveau document | 1,00 / 1,00 / 0,97 (base et fine-tuné) | non détaillé ici |
| `en/` | jeu difficile, section, niveau document | base 0,95 / 0,95 / 0,95, fine-tuné 0,95 / 1,00 / 0,96 | voir `en/README.md` |

À retenir :
- **`ar/`** : le fine-tuning améliore fortement la recherche translingue (R@10 de 0,50 à
  0,88 ; MRR de 0,17 à 0,76).
- **`fr/`** : le reranker améliore nettement le MRR et surtout le cas translingue ; le
  fine-tuning de l'encodeur aide surtout la recherche hybride avant reranking.
- **`en/`** : le jeu principal est saturé (la base atteint déjà 1,00) ; sur le jeu difficile,
  le fine-tuning n'apporte pas de gain démontré.

> **Ces chiffres ne se comparent pas directement entre tranches** : les langues de questions,
> les pipelines (dense, hybride, reranking), les jeux de questions et les niveaux
> d'évaluation (document ou passage) diffèrent. Avec 20 questions par tranche, une seule
> question change un Recall de 0,05 (ou 0,125 sur un sous-groupe de 8) : ces résultats
> indiquent des tendances, pas des preuves. Les détails sont dans le README de chaque tranche.

## 5. Modèles et Hugging Face

Les modèles fine-tunés dépassent 1 Go : ils ne sont **pas dans Git** et sont hébergés sur
Hugging Face.

| Tranche | Contenu | Dépôt Hugging Face |
|---|---|---|
| `fr/` | encodeur e5 fine-tuné | [`nounou567/lingua-rag-e5-fr-ft`](https://huggingface.co/nounou567/lingua-rag-e5-fr-ft) |
| `ar/` | `multilingual-e5-base` fine-tuné | [`nounou567/lingua-rag-e5-ar-ft`](https://huggingface.co/nounou567/lingua-rag-e5-ar-ft) |
| `en/` | adaptateur LoRA (`lora_weights.pt`, environ 9 Mo) sur `BAAI/bge-m3` | *à compléter (dépôt de la personne C)* |

Les dépôts `fr/` et `ar/` sont **publics** : aucun compte ni jeton n'est nécessaire pour
télécharger les modèles. Ils sont téléchargés au premier lancement puis gardés en cache.

```
# fr/.env
FR_EMBED_MODEL=nounou567/lingua-rag-e5-fr-ft

# ar/.env  (mode fine-tuné : RAG_VARIANTE=ft)
AR_FT_MODEL=nounou567/lingua-rag-e5-ar-ft
```

Pour publier ou mettre à jour les modèles `fr` et `ar` depuis la racine du dépôt :

```bash
hf auth login
python upload_models_hf.py --user nounou567            # fr + ar
python upload_models_hf.py --user nounou567 --only ar  # un seul
```

Si l'encodeur change, il faut **réindexer** : les vecteurs doivent venir du même modèle que
celui qui encode les questions.

## 6. Structure du dépôt

```
LinguaRAG/
|-- ar/                  tranche arabe (src/, configs/, eval/, results/, tests/, README.md)
|-- fr/                  tranche française (src/, configs/, results/, README.md)
|-- en/                  tranche anglaise (src/, configs/, eval/, results/, tests/, README.md)
|-- contract/            contrat commun : corpus.csv, params.yaml, schémas JSON,
|                        mcp_tools.json, validate.py
|-- data/                PDF du corpus (hors Git)
|-- upload_models_hf.py  publication des modèles fr et ar sur Hugging Face
|-- Makefile             commandes communes (make <cible> P=<ar|fr|en>)
|-- requirements.txt     dépendances communes
`-- README.md
```

Les modèles (`*/models/`), les bases vectorielles locales, les données dérivées et les
fichiers `.env` sont hors Git.

## 7. Installation

Prérequis communs : Python 3, les PDF du corpus dans `data/`, une clé API Groq, et Docker
pour les tranches qui utilisent un serveur Qdrant (`ar/` et `en/`).

```bash
# Linux / macOS
make setup P=ar      # ou P=en

# Windows (PowerShell / cmd)
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Démarrer Qdrant (une seule fois ; les données sont conservées dans un volume) :

```bash
docker run -d --name qdrant -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
```

Configurer les secrets : copier le fichier `.env.example` de la tranche en `.env` et
renseigner les clés (Groq, Hugging Face). **Aucune clé, aucun jeton ni fichier `.env` n'est
versionné.**

La tranche `fr/` utilise Qdrant en **mode local** : aucun serveur à démarrer, mais un seul
processus peut ouvrir la base à la fois (fermer l'application avant d'indexer ou d'évaluer).

## 8. Utilisation

Toutes les commandes se lancent depuis la racine du dépôt.

| Étape | `ar/` et `en/` | `fr/` |
|---|---|---|
| Ingestion | `make ingest P=<ar\|en>` | intégrée à l'indexation |
| Indexation | `make index P=<ar\|en>` | `python fr\src\index.py` |
| Évaluation | `make eval P=<ar\|en>` | `python fr\src\eval_pipeline_fr.py` |
| Fine-tuning | `make finetune P=<ar\|en>` | entraînement sur Kaggle (voir `fr/README.md`) |
| Serveur MCP | `make serve P=<ar\|en>` | voir `fr/README.md` |
| Application web | | `python -m streamlit run app.py` |
| Contrôles | `make check P=<ar\|en>` | |

`make check` enchaîne la validation du contrat (`contract/validate.py`), les tests
(`pytest`) et le formatage (`ruff`). À lancer avant chaque pull request.

Sous Windows sans `make`, chaque README de tranche donne les commandes `python -m ...`
équivalentes.

## 9. Serveur MCP

Les trois tranches exposent **les mêmes trois outils**, avec les mêmes signatures
(`contract/mcp_tools.json`) :

| Outil | Rôle |
|---|---|
| `ingest_document(path, doc_id)` | ingère un PDF et l'ajoute à l'index sans recalculer les autres |
| `search_by_language(query, langue, k)` | recherche ; `langue` = `ar`, `fr` ou `en` filtre sur la langue du document, vide = toutes les langues (recherche translingue) |
| `answer_with_citations(query, k)` | réponse du LLM avec citations (document et page ou section) |

Transport stdio. Chaque tranche fournit un client de démonstration (`ar/demo_client.py`,
`en/tests/demo_client.py`) qui lance le serveur, liste les outils puis pose une question
« même langue » et une question translingue.

Les valeurs reçues d'un client externe sont contrôlées : par exemple, `en/` n'accepte que
des PDF situés dans `data/` et des `doc_id` simples (lettres, chiffres, `-`, `_`).

## 10. Évaluation commune

- **Questions** : 20 par tranche, dont au moins 8 translingues. Chaque réponse attendue
  (document, page ou section) est vérifiée dans le texte des passages.
- **Succès** : un passage est correct s'il vient du bon document **et** de la bonne page ou
  section (`en/` rapporte aussi un niveau « document » seul).
- **Métriques** : Recall@5, Recall@10 et MRR, au total puis par type de question (même
  langue, translingue).
- **Sortie** : `results/results.json` de chaque tranche, écrit par le code (jamais à la
  main) et conforme à `contract/results_schema.json`.
- **Pas de fuite** : les passages qui portent les réponses des questions d'évaluation sont
  exclus des données de fine-tuning.

## 11. Reproductibilité

- Graine commune (`42`), modèle de base et paramètres partagés : `contract/params.yaml` ;
  choix propres à chaque tranche : `configs/config.yaml` (`ar/`, `fr/`, `en/`).
- Chaque `results.json` note le commit, la date, la graine et le modèle ; les modèles
  fine-tunés ajoutent une empreinte SHA-256 de leurs poids et leurs hyperparamètres.
- Les entraînements ont été faits sur GPU Kaggle ; les poids publiés sont ceux évalués en
  local. Deux entraînements sur GPU peuvent donner des poids légèrement différents, même
  avec une graine fixe.
- Modifier l'ingestion (découpage, nettoyage) change les passages, donc l'index, les
  données d'entraînement et les mesures : relancer l'indexation, puis le fine-tuning.
- Python 3.14 pour `ar/` ; versions épinglées dans `requirements.txt`.

### Couche LangChain

Chaque tranche (`ar/`, `fr/`, `en/`) dispose d'une version LangChain du pipeline, dans
`src/langchain_rag.py`. Elle est **additive** : `retrieve.py`, `rerank.py` et `generate.py`
restent inchangés et servent de référence.

```
question
  |-- Retriever LangChain (BaseRetriever) : enveloppe la recherche existante de la tranche
  |-- ChatPromptTemplate : mêmes instructions que generate.py
  |-- ChatGroq : même modèle, même température
  `-- StrOutputParser puis extraction des citations
```

| Tranche | Retriever | Fonction | Lancement |
|---|---|---|---|
| `ar/` | `ArabicRetriever` | `answer_lc(query, k, passages=None, llm=None)` | `python -m ar.src.langchain_rag "question"` |
| `fr/` | `HybridRerankRetriever` | `answer_lc(query, k, langue)` | `python fr/src/langchain_rag.py` |
| `en/` | `EnglishRetriever` | `answer_lc(query, k, passages=None, llm=None)` | `python -m en.src.langchain_rag "question"` |

`answer_lc` a le même contrat que `generate.answer` (`reponse`, `citations`). Les tests
comparent les deux sorties avec un faux LLM : elles sont identiques. Les briques
(retriever, prompt, LLM, parser) sont interchangeables, par exemple pour changer de LLM.

Dépendances : `pip install langchain-core langchain-groq`.
Tests : `python -m pytest ar/tests/test_langchain_ar.py fr/tests/test_langchain.py en/tests/test_langchain_en.py`
(un fichier par commande si pytest signale un conflit de noms).

## 12. Limites

- **Peu de questions** (20 par tranche) : aucun test statistique n'est fiable à cette taille ;
  un seul entraînement et une seule graine.
- **Corpus restreint** (17 documents, un seul domaine) : pas de conclusion sur d'autres
  corpus ou d'autres langues de questions.
- **Extraction du texte arabe** : l'ordre des mots est corrigé page par page, mais certaines
  lignes (listes à puces) et des ligatures mal encodées peuvent rester bruitées, ce qui
  peut pénaliser les questions translingues vers des documents arabes.
- **Données de fine-tuning générées par un LLM** : de qualité inégale, non relues à la main.
- **Documents parallèles** : quand une même publication existe en plusieurs langues, seul
  le bon document de la langue attendue compte dans certaines métriques, ce qui peut sous-estimer
  le Recall.
- **Modèles sur Hugging Face** : téléchargement d'environ 1 Go au premier lancement, dépôts
  publics : vérifier que la licence des documents de l'OMS utilisés pour générer les données
  d'entraînement le permet.
- **Génération par API** : soumise aux limites de débit de l'offre gratuite Groq.
- **Aucune relecture médicale** : l'assistant rapporte les documents et ne remplace pas un
  avis de santé.

## 13. Équipe

| Tranche | Personne |
|---|---|
| `ar/` | Nourhene |
| `fr/` | Tassnim |
| `en/` | Oumaima |

Projet réalisé dans le cadre d'un travail de groupe à trois (une tranche par langue).

## Licence et sources

 Les documents du corpus sont des publications de l'Organisation mondiale de
la santé : respecter leurs conditions de réutilisation avant toute diffusion publique des
données ou des modèles.
