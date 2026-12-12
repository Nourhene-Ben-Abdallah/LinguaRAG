"""Évalue le pipeline fr complet avec l'encodeur courant (voir qdrant_store.py).

Deux méthodes, sans filtre de langue (nécessaire pour le translingue) :
  - hybride : BM25 + dense + RRF
  - hybride + reranker de base : les 30 premiers candidats reclassés

Lancement : python fr/src/eval_pipeline_fr.py
N'écrase pas fr/results/results.json : écrit fr/results/pipeline_<encodeur>.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qdrant_store import COLLECTION_NAME, FR_DIR, MODEL_NAME  # noqa: E402
from rerank import search_reranked  # noqa: E402
from retrieve import search  # noqa: E402

QUESTIONS = FR_DIR / "eval" / "questions.jsonl"
RESULTS_DIR = FR_DIR / "results"


def en_liste(valeur):
    return valeur if isinstance(valeur, list) else [valeur]


def pages_attendues(q):
    return {
        (str(d), str(p))
        for d in en_liste(q["doc_id_attendu"])
        for p in en_liste(q["page_ou_section_attendue"])
    }


def rang(passages, attendus):
    for i, p in enumerate(passages, start=1):
        if (str(p["doc_id"]), str(p["page_ou_section"])) in attendus:
            return i
    return None


def metriques(rangs):
    n = len(rangs)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "recall@5": round(sum(1 for r in rangs if r and r <= 5) / n, 3),
        "recall@10": round(sum(1 for r in rangs if r and r <= 10) / n, 3),
        "mrr": round(sum(1 / r for r in rangs if r) / n, 3),
    }


def main():
    questions = [
        json.loads(ligne)
        for ligne in QUESTIONS.read_text(encoding="utf-8").splitlines()
        if ligne.strip()
    ]

    methodes = {
        "hybride": lambda q: search(q, k=10),
        "hybride_reranker_base": lambda q: search_reranked(
            q, k=10, candidats=30, modele_type="base"
        ),
    }

    rapport = {"encodeur": MODEL_NAME, "collection": COLLECTION_NAME, "methodes": {}}

    for nom, fonction in methodes.items():
        groupes = {"total": [], "meme_langue": [], "translingue": []}
        for q in questions:
            doc = en_liste(q["doc_id_attendu"])[0]
            langue_doc = str(doc).rsplit("_", 1)[-1]
            r = rang(fonction(q["question"]), pages_attendues(q))
            groupe = (
                "meme_langue" if q["langue_question"] == langue_doc else "translingue"
            )
            groupes["total"].append(r)
            groupes[groupe].append(r)
        rapport["methodes"][nom] = {g: metriques(v) for g, v in groupes.items()}

    print(f"\nEncodeur : {MODEL_NAME}  |  collection : {COLLECTION_NAME}")
    for nom, groupes in rapport["methodes"].items():
        print(f"\n{nom}")
        for groupe, m in groupes.items():
            print(
                f"  {groupe:<12} R@5={m.get('recall@5')}  "
                f"R@10={m.get('recall@10')}  MRR={m.get('mrr')}  (n={m['n']})"
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # nom court du modèle : un chemin Windows contient ':' (interdit dans un nom de fichier)
    slug = Path(MODEL_NAME.replace("\\", "/")).name
    sortie = RESULTS_DIR / f"pipeline_{slug}.json"
    sortie.write_text(
        json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nrésultats enregistrés : {sortie}")


if __name__ == "__main__":
    main()
