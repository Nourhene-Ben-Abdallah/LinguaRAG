"""Configuration, client Qdrant et encodeur partagés par index.py et retrieve.py (pipeline fr).

Client, deux modes :
- QDRANT_URL défini (env, fr/.env ou secrets de l'hébergeur) -> Qdrant hébergé
  (QDRANT_API_KEY en plus si le serveur en demande une) ;
- sinon -> base locale dans fr/data_derived/qdrant_db (aucun serveur à lancer).

Encodeur, deux modes :
- FR_EMBED_MODEL absent -> MiniLM d'origine, collection docs_fr ;
- FR_EMBED_MODEL défini (chemin local ou dépôt Hugging Face, par exemple
  TON_COMPTE/linguarag-e5-fr-ft) -> ce modèle, collection docs_fr_ft.
  Si le nom contient "e5", les préfixes "query: " / "passage: " sont ajoutés.
  FR_COLLECTION permet de forcer un autre nom de collection.
"""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

ROOT = Path(__file__).resolve().parents[2]
FR_DIR = ROOT / "fr"

# Charge fr/.env (QDRANT_URL, QDRANT_API_KEY, GROQ_API_KEY, FR_EMBED_MODEL, HF_TOKEN)
load_dotenv(FR_DIR / ".env")

LOCAL_DB_PATH = FR_DIR / "data_derived" / "qdrant_db"

MODEL_NAME_BASE = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_NAME = os.getenv("FR_EMBED_MODEL") or MODEL_NAME_BASE
COLLECTION_NAME = os.getenv("FR_COLLECTION") or (
    "docs_fr" if MODEL_NAME == MODEL_NAME_BASE else "docs_fr_ft"
)
USE_E5 = "e5" in MODEL_NAME.lower()


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    """Un seul client par processus (le mode local verrouille le dossier)."""
    url = os.getenv("QDRANT_URL")
    if url:
        return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY") or None)
    LOCAL_DB_PATH.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(LOCAL_DB_PATH))


def langue_filter(langue):
    """Filtre sur la langue du document (fr, en, ar) ; None = pas de filtre."""
    if not langue:
        return None
    return models.Filter(
        must=[
            models.FieldCondition(
                key="langue", match=models.MatchValue(value=langue)
            )
        ]
    )


def _prefixe(nature):
    return f"{nature}: " if USE_E5 else ""


def embed_passages(model, textes, **kwargs):
    """Vecteurs normalisés des passages (préfixe 'passage: ' pour e5)."""
    p = _prefixe("passage")
    return model.encode([p + t for t in textes], normalize_embeddings=True, **kwargs)


def embed_query(model, question):
    """Vecteur normalisé de la question (préfixe 'query: ' pour e5)."""
    return model.encode(_prefixe("query") + question, normalize_embeddings=True)
