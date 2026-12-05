"""Construction de l'index vectoriel Qdrant (collection docs_fr).

Entrée : fr/data_derived/chunks.json (produit par ingest.py).
Lancement : python fr/src/index.py
"""

import json
import uuid

from qdrant_client import models
from sentence_transformers import SentenceTransformer

from qdrant_store import (
    COLLECTION_NAME,
    FR_DIR,
    MODEL_NAME,
    get_client,
)

CHUNKS_FILE = FR_DIR / "data_derived" / "chunks.json"


def point_id(chunk_id):
    """Identifiant stable : réindexer un chunk remplace son point au lieu de le dupliquer."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, str(chunk_id)))


def build_index(chunks, config=None):
    # Chargement de la configuration
    config = config or {}
    model_name = config.get("model_name", MODEL_NAME)
    collection_name = config.get("collection_name", COLLECTION_NAME)

    # Chargement du modèle multilingue
    print("Chargement du modèle d'embeddings...")
    model = SentenceTransformer(model_name)

    # Transformation des textes en vecteurs
    print("Génération des embeddings...")
    texts = [chunk["texte"] for chunk in chunks]
    embeddings = model.encode(
        texts,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # Création de la collection si besoin (distance cosinus, comme avant)
    client = get_client()
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name,
            vectors_config=models.VectorParams(
                size=int(embeddings.shape[1]),
                distance=models.Distance.COSINE,
            ),
        )
        for champ in ("langue", "doc_id"):
            client.create_payload_index(
                collection_name, champ, models.PayloadSchemaType.KEYWORD
            )

    # Le texte et les métadonnées sont stockés dans le payload
    points = [
        models.PointStruct(
            id=point_id(chunk["chunk_id"]),
            vector=vecteur.tolist(),
            payload={
                "chunk_id": str(chunk["chunk_id"]),
                "doc_id": str(chunk["doc_id"]),
                "langue": str(chunk["langue"]),
                "page_ou_section": str(chunk["page_ou_section"]),
                "version": str(chunk["version"]),
                "texte": chunk["texte"],
            },
        )
        for chunk, vecteur in zip(chunks, embeddings)
    ]

    print("Enregistrement dans Qdrant...")
    for debut in range(0, len(points), 128):
        client.upsert(collection_name, points=points[debut : debut + 128])

    return client


def main():
    # Vérification du fichier des chunks
    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {CHUNKS_FILE} (lance d'abord ingest.py)"
        )

    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    print(f"Chunks chargés : {len(chunks)}")

    client = build_index(chunks)

    total = client.count(COLLECTION_NAME, exact=True).count
    print("INDEXATION TERMINÉE")
    print(f"Collection : {COLLECTION_NAME}")
    print(f"Chunks indexés : {total}")


if __name__ == "__main__":
    main()
