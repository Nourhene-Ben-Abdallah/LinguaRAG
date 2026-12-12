# LinguaRAG — dossier `fr/` (questions en français)

Assistant documentaire **arabe – français – anglais** sur la santé publique (publications de l'OMS).
Ce dossier est la tranche **questions en français** du projet : recherche hybride, reranking,
fine-tuning de l'encodeur, évaluation et génération avec citations.

| | |
|---|---|
| Langue des questions | français (`fr`) ; les questions en anglais sont aussi acceptées |
| Base vectorielle | Qdrant en mode local (`fr/data_derived/qdrant_db`) |
| Collection | `docs_fr_ft` (340 passages) |
| Recherche | **hybride** : BM25 (lexical) + dense (embeddings) |
| Encodeur | `e5_fr_ft` : modèle e5 **fine-tuné**, publié sur Hugging Face : [`nounou567/lingua-rag-e5-fr-ft`](https://huggingface.co/nounou567/lingua-rag-e5-fr-ft) |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (version de base) |
| Génération | `openai/gpt-oss-120b` via l'API Groq |

> **Avertissement.** L'assistant répond **à partir des documents** et cite ses sources
> (document + page). Il ne donne pas de conseil médical.

## 1. Structure du dossier

```
fr/
├── configs/config.yaml        métadonnées de la tranche (variante, découpage, fine-tuning)
├── src/
│   ├── qdrant_store.py        encodeur, collection et client Qdrant
│   ├── index.py               calcul des embeddings et indexation dans Qdrant
│   ├── retrieve.py            recherche hybride BM25 + dense
│   ├── rerank.py              reranking par cross-encoder
│   └── eval_pipeline_fr.py    évaluation du pipeline (Recall@k, MRR)
├── models/
│   └── e5_fr_ft/              copie locale optionnelle de l'encodeur (hors Git ; la source est Hugging Face)
├── data_derived/qdrant_db/    base Qdrant locale (hors Git)
├── results/                   résultats d'évaluation (JSON)
└── .env                       clés et variables locales (hors Git)
```

## 2. Installation

Prérequis : Python 3, une clé API Groq et une connexion Internet (l'encodeur public est
téléchargé depuis Hugging Face au premier lancement).

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Créer `fr/.env` (jamais versionné) :

```
GROQ_API_KEY=ta_clé_groq
FR_EMBED_MODEL=nounou567/lingua-rag-e5-fr-ft
```

L'encodeur est téléchargé au premier lancement, puis gardé dans le cache Hugging Face.
Pour utiliser une copie locale à la place, mettre son chemin dans `FR_EMBED_MODEL`
(par exemple `C:/chemin/vers/LinguaRAG/fr/models/e5_fr_ft`).

| Variable | Rôle |
|---|---|
| `FR_EMBED_MODEL` | encodeur : dépôt Hugging Face (`nounou567/lingua-rag-e5-fr-ft`) ou chemin local. Absent : MiniLM d'origine et collection `docs_fr` |
| `FR_COLLECTION` | nom de la collection. Par défaut : `docs_fr` (MiniLM) ou `docs_fr_ft` (autre encodeur) |
| `GROQ_API_KEY` | clé de l'API Groq pour la génération |
| `QDRANT_URL`, `QDRANT_API_KEY` | uniquement pour un serveur Qdrant distant (sinon base locale) |
| `HF_TOKEN` | optionnel : inutile tant que le dépôt de l'encodeur est public ; à définir seulement s'il repasse en privé |

## 3. Utilisation

Toutes les commandes se lancent depuis la racine du dépôt.

| Étape | Commande | Effet |
|---|---|---|
| Indexation | `python fr\src\index.py` | calcule les embeddings et crée la collection `docs_fr_ft` (environ 3 minutes) |
| Évaluation | `python fr\src\eval_pipeline_fr.py` | écrit `fr\results\pipeline_e5_fr_ft.json` |
| Application | `python -m streamlit run app.py` | interface web (modes fr, en, ar) |

**Réindexer** (`index.py`) chaque fois que l'encodeur change : les vecteurs doivent venir du
même modèle que celui qui encode les questions. Changer seulement la source (chemin local
ou Hugging Face) ne demande pas de réindexer, tant que ce sont les mêmes poids.

## 4. Méthode

1. **Découpage** : passages d'environ 500 caractères, chevauchement de 50.
2. **Recherche hybride** : BM25 et recherche dense (e5 fine-tuné) donnent chacun des
   candidats, qui sont fusionnés.
3. **Reranking** : les 30 meilleurs candidats sont reclassés par un cross-encoder
   (question + passage), puis les `k` meilleurs sont gardés.
4. **Génération** : les passages sont envoyés au LLM (Groq), qui répond uniquement à partir
   d'eux et cite ses sources. La fonction est partagée avec le pipeline arabe (`ar/src/generate.py`).
5. **Évaluation** : Recall@5, Recall@10 et MRR sur 20 questions, au total puis séparés en
   questions de **même langue** (12) et **translingues** (8).

## 5. Résultats

Format : `R@5 / R@10 / MRR`. 20 questions (12 même langue, 8 translingues).

### 5.1 Pipeline final (encodeur `e5_fr_ft`, collection `docs_fr_ft`)

| Configuration | Ensemble (n=20) | Même langue (n=12) | Translingue (n=8) |
|---|---|---|---|
| Hybride (BM25 + dense) | 0.80 / 1.00 / 0.495 | 0.917 / 1.00 / 0.547 | 0.625 / 1.00 / 0.418 |
| Hybride + reranker (base) | 0.90 / 0.95 / 0.682 | 0.833 / 0.917 / 0.588 | 1.00 / 1.00 / 0.823 |

### 5.2 Apport du fine-tuning : MiniLM d'origine vs `e5_fr_ft`

MiniLM = `paraphrase-multilingual-MiniLM-L12-v2`, collection `docs_fr`.

| Configuration | Ensemble | Même langue | Translingue |
|---|---|---|---|
| MiniLM, hybride | 0.55 / 0.90 / 0.343 | 0.75 / 1.00 / 0.468 | 0.25 / 0.75 / 0.155 |
| **e5_fr_ft, hybride** | **0.80 / 1.00 / 0.495** | **0.917 / 1.00 / 0.547** | **0.625 / 1.00 / 0.418** |
| MiniLM, hybride + reranker | 0.80 / 0.90 / 0.686 | 0.833 / 0.917 / 0.686 | 0.75 / 0.875 / 0.688 |
| **e5_fr_ft, hybride + reranker** | **0.90 / 0.95 / 0.682** | 0.833 / 0.917 / 0.588 | **1.00 / 1.00 / 0.823** |

### 5.3 Comparaison des encodeurs en recherche dense seule

| Encodeur | Ensemble | Même langue | Translingue |
|---|---|---|---|
| MiniLM (base) | 0.55 / 0.70 / 0.320 | 0.583 / 0.667 / 0.327 | 0.50 / 0.75 / 0.310 |
| e5 (base, non fine-tuné) | 0.70 / 0.75 / 0.428 | 0.917 / 1.00 / 0.637 | 0.375 / 0.375 / 0.115 |

### Lecture des résultats

- **Le fine-tuning améliore surtout la recherche hybride** : R@5 de 0.55 à 0.80 et MRR de
  0.343 à 0.495. Le gain est le plus net en translingue (R@5 de 0.25 à 0.625, R@10 de 0.75 à 1.00).
- **Le reranker améliore nettement le MRR** : de 0.495 à 0.682 sur l'ensemble, surtout en
  translingue (MRR de 0.418 à 0.823, R@5 de 0.625 à 1.00).
- **Après reranking, l'avantage du fine-tuning se réduit** : le MRR d'ensemble est quasi
  identique (0.686 pour MiniLM, 0.682 pour e5_fr_ft). Le reranker compense en partie un
  encodeur plus faible ; le fine-tuning garde un intérêt en R@5 (0.80 → 0.90) et en translingue.
- **e5 non fine-tuné est faible en translingue** (dense seul, R@10 = 0.375), alors qu'il est
  très bon en même langue. Le fine-tuning corrige ce point : c'est son principal apport.
- **En même langue, avec reranker, R@10 passe de 1.00 à 0.917**, soit un seul document raté
  sur 12 : l'échantillon est trop petit pour conclure.

## 6. Modèles

- **Encodeur** : `nounou567/lingua-rag-e5-fr-ft` sur Hugging Face, un modèle e5 fine-tuné
  (entraînement sur Kaggle). Modèle de départ, données et hyperparamètres : *à compléter*
  (à reporter aussi dans la model card du dépôt).
- **Reranker** : `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, téléchargé automatiquement
  depuis Hugging Face. `rerank.py` charge en priorité une version fine-tunée si le dossier
  `fr/models/cross_encoder_finetuned_v2` existe ; il est absent pour l'instant, donc la
  version de base est utilisée (et celle de l'évaluation ci-dessus).
- **Génération** : `openai/gpt-oss-120b` (réglé dans `ar/configs/config.yaml`, clé `llm_model`).

## 7. Limites

- **Peu de questions** : 20 au total. Une question vaut 0.05 de Recall ; aucun test
  statistique n'est fiable à cette taille, et les écarts du tableau 5.2 sont à lire comme des tendances.
- **Reranker non fine-tuné** : les résultats avec reranker sont ceux du modèle de base.
- **Base locale monoclient** : Qdrant en mode local n'accepte qu'un seul processus à la fois.
  Fermer l'application avant de lancer `index.py` ou l'évaluation, et inversement.
- **Poids hors Git** : l'encodeur (plus de 1 Go) est hébergé sur Hugging Face
  (`nounou567/lingua-rag-e5-fr-ft`), pas dans le dépôt Git. Le dépôt est public : aucun
  compte ni jeton n'est nécessaire. Un téléchargement d'environ 1 Go a lieu au premier lancement.
- **Génération par API** : soumise aux limites de tokens par minute de l'offre gratuite Groq.

## 8. Reproductibilité

- Les choix propres à cette tranche sont dans `fr/configs/config.yaml`.
- Chaque évaluation écrit un JSON dans `fr/results/`, nommé d'après l'encodeur.
- Aucune clé, aucun jeton Hugging Face ni fichier `.env` dans le dépôt.
- Les poids de l'encodeur sont versionnés sur Hugging Face ; le script `upload_models_hf.py`
  (racine du dépôt) les publie.
- Jeu de questions d'évaluation, graine et paramètres d'entraînement de l'encodeur : *à compléter*.