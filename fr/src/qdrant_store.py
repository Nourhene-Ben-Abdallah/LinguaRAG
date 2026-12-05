"""Configuration et client Qdrant partagés par index.py et retrieve.py (pipeline fr).

Deux modes, choisis automatiquement :
- QDRANT_URL défini (env, fr/.env ou secrets de l'hébergeur) -> Qdrant hébergé
  (QDRANT_API_KEY en plus si le serveur en demande une) ;
- sinon -> base locale dans fr/data_derived/qdrant_db (aucun serveur à lancer).
"""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

ROOT = Path(__file__).resolve().parents[2]
FR_DIR = ROOT / "fr"

# Charge fr/.env (QDRANT_URL, QDRANT_API_KEY, GROQ_API_KEY)
load_dotenv(FR_DIR / ".env")

LOCAL_DB_PATH = FR_DIR / "data_derived" / "qdrant_db"
COLLECTION_NAME = "docs_fr"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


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
