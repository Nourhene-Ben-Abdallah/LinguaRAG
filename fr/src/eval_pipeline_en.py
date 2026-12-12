"""Évalue le pipeline fr (BM25 + encodeur courant + reranker de base) sur un jeu de
questions anglaises du dossier en/eval/.

Critère : la bonne page (champ page_attendue), pas la section.
Deux réglages du filtre de langue :
  - sans_filtre : cherche dans les 17 documents ;
  - filtre_langue_question : cherche seulement dans la langue de la question.

Lancement :
    python fr/src/eval_pipeline_en.py                      (questions.jsonl)
    python fr/src/eval_pipeline_en.py questions_hard.jsonl (jeu difficile)
Écrit fr/results/pipeline_en_<jeu>_<encodeur>.json (n'écrase pas les autres jeux).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_pipeline_fr import en_liste, metriques, rang  # noqa: E402
from qdrant_store import COLLECTION_NAME, FR_DIR, MODEL_NAME, ROOT  # noqa: E402
from rerank import search_reranked  # noqa: E402
from retrieve import search  # noqa: E402

NOM_JEU = sys.argv[1] if len(sys.argv) > 1 else "questions.jsonl"
QUESTIONS = ROOT / "en" / "eval" / NOM_JEU
RESULTS_DIR = FR_DIR / "results"

METHODES = {
    "hybride": lambda q, langue: search(q, k=10, langue=langue),
    "hybride_reranker_base": lambda q, langue: search_reranked(
        q, k=10, candidats=30, langue=langue, modele_type="base"
    ),
}

REGLAGES = {
    "sans_filtre": lambda q: None,
    "filtre_langue_question": lambda q: q["langue_question"],
}


def main():
    if not QUESTIONS.exists():
        raise SystemExit(f"Fichier introuvable : {QUESTIONS}")

    questions = [
        json.loads(ligne)
        for ligne in QUESTIONS.read_text(encoding="utf-8").splitlines()
        if ligne.strip()
    ]
    print(f"Jeu de questions : {QUESTIONS.name} ({len(questions)} questions)")

    manquantes = [q["question"] for q in questions if q.get("page_attendue") is None]
    if manquantes:
        raise SystemExit(
            f"{len(manquantes)} questions sans page_attendue. "
            f"Clés de la première question : {list(questions[0].keys())}"
        )

    rapport = {
        "jeu": QUESTIONS.name,
        "encodeur": MODEL_NAME,
        "collection": COLLECTION_NAME,
        "resultats": {},
    }
    echecs = []

    for reglage, choix_langue in REGLAGES.items():
        for nom, methode in METHODES.items():
            groupes = {"total": [], "meme_langue": [], "translingue": []}
            for q in questions:
                attendus = {
                    (str(d), str(q["page_attendue"]))
                    for d in en_liste(q["doc_id_attendu"])
                }
                r = rang(methode(q["question"], choix_langue(q)), attendus)
                doc = str(en_liste(q["doc_id_attendu"])[0])
                groupe = (
                    "meme_langue"
                    if q["langue_question"] == doc.rsplit("_", 1)[-1]
                    else "translingue"
                )
                groupes["total"].append(r)
                groupes[groupe].append(r)
                if (
                    reglage == "sans_filtre"
                    and nom == "hybride_reranker_base"
                    and (r is None or r > 5)
                ):
                    echecs.append(
                        {
                            "question": q["question"],
                            "attendu": sorted(attendus),
                            "rang": r,
                        }
                    )
            rapport["resultats"][f"{reglage} | {nom}"] = {
                g: metriques(v) for g, v in groupes.items()
            }

    rapport["echecs_sans_filtre_reranker"] = echecs

    print(f"\nEncodeur : {MODEL_NAME}  |  collection : {COLLECTION_NAME}")
    for cle, groupes in rapport["resultats"].items():
        print(f"\n{cle}")
        for groupe, m in groupes.items():
            print(
                f"  {groupe:<12} R@5={m.get('recall@5')}  "
                f"R@10={m.get('recall@10')}  MRR={m.get('mrr')}  (n={m['n']})"
            )

    if echecs:
        print("\nQuestions hors du top 5 (sans filtre + reranker) :")
        for e in echecs:
            print(
                f"  rang={e['rang']}  {e['question'][:80]}  -> attendu {e['attendu']}"
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # nom court du modèle : un chemin Windows contient ':' (interdit dans un nom de fichier)
    slug = Path(MODEL_NAME.replace("\\", "/")).name
    sortie = RESULTS_DIR / f"pipeline_en_{QUESTIONS.stem}_{slug}.json"
    sortie.write_text(
        json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nrésultats enregistrés : {sortie}")


if __name__ == "__main__":
    main()
