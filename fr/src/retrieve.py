"""Recherche hybride BM25 + dense (Qdrant) avec fusion RRF.

Même interface que la version ChromaDB :
search(query, k, langue) -> [{texte, score, doc_id, langue, page_ou_section, version}]

L'encodeur dense et la collection dépendent de FR_EMBED_MODEL (voir qdrant_store.py).
"""

import re
from functools import lru_cache

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from qdrant_store import (
    COLLECTION_NAME,
    MODEL_NAME,
    embed_query,
    get_client,
    langue_filter,
)

# Chargement du modèle et du client
model = SentenceTransformer(MODEL_NAME)
client = get_client()

if not client.collection_exists(COLLECTION_NAME):
    raise RuntimeError(
        f"Collection Qdrant '{COLLECTION_NAME}' introuvable "
        f"(encodeur : {MODEL_NAME}). "
        "Construis l'index avec la même configuration : python fr/src/index.py"
    )


def tokenize(texte):
    # Découpage du texte en mots en conservant les accents
    return re.findall(r"\w+", texte.lower(), flags=re.UNICODE)


@lru_cache(maxsize=4)
def _corpus(langue):
    """Charge une fois les passages (filtrés par langue) et le modèle BM25."""
    filtre = langue_filter(langue)
    points = []
    offset = None

    while True:
        lot, offset = client.scroll(
            COLLECTION_NAME,
            scroll_filter=filtre,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(lot)
        if offset is None:
            break

    if not points:
        return [], [], None

    ids = [str(p.id) for p in points]
    payloads = [p.payload for p in points]
    bm25 = BM25Okapi([tokenize(p["texte"]) for p in payloads])
    return ids, payloads, bm25


def search(query, k=10, langue=None):
    # Vérification des paramètres
    if k <= 0 or not query.strip():
        return []

    ids, payloads, bm25 = _corpus(langue)
    if not ids:
        return []

    # Classement BM25
    scores_bm25 = bm25.get_scores(tokenize(query))
    classement_bm25 = sorted(
        range(len(ids)),
        key=lambda i: scores_bm25[i],
        reverse=True,
    )

    # Recherche sémantique dense dans Qdrant
    query_embedding = embed_query(model, query).tolist()

    resultats_dense = client.query_points(
        COLLECTION_NAME,
        query=query_embedding,
        limit=min(len(ids), max(k * 3, 20)),
        query_filter=langue_filter(langue),
        with_payload=False,
    ).points

    # Fusion des classements avec Reciprocal Rank Fusion
    scores_rrf = {}
    constante_rrf = 60

    for rang, indice in enumerate(classement_bm25, start=1):
        identifiant = ids[indice]
        scores_rrf[identifiant] = (
            scores_rrf.get(identifiant, 0) + 1 / (constante_rrf + rang)
        )

    for rang, point in enumerate(resultats_dense, start=1):
        identifiant = str(point.id)
        scores_rrf[identifiant] = (
            scores_rrf.get(identifiant, 0) + 1 / (constante_rrf + rang)
        )

    # Sélection des meilleurs passages
    meilleurs_ids = sorted(
        scores_rrf,
        key=scores_rrf.get,
        reverse=True,
    )[:k]

    index_par_id = {identifiant: i for i, identifiant in enumerate(ids)}

    passages = []
    for identifiant in meilleurs_ids:
        payload = payloads[index_par_id[identifiant]]
        passages.append(
            {
                "texte": payload["texte"],
                "score": round(scores_rrf[identifiant], 6),
                "doc_id": payload["doc_id"],
                "langue": payload["langue"],
                "page_ou_section": payload["page_ou_section"],
                "version": payload["version"],
            }
        )

    return passages


if __name__ == "__main__":
    # Test de la recherche hybride
    question = "Quels sont les symptômes du diabète ?"
    resultats = search(question, k=3, langue="fr")

    print(f"\nQuestion : {question}")
    print(f"Passages trouvés : {len(resultats)}")

    for i, passage in enumerate(resultats, start=1):
        print(f"\n--- Passage {i} ---")
        print(f"Document : {passage['doc_id']}")
        print(f"Page : {passage['page_ou_section']}")
        print(f"Score RRF : {passage['score']:.6f}")
        print(f"Texte : {passage['texte'][:400]}")
