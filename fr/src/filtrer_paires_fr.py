"""Contrôle de fuite et nettoyage des paires d'entraînement du pipeline fr.

Compare les pages utilisées pour générer les paires (fr/data_derived/pairs_ft.jsonl)
aux pages visées par les questions d'évaluation :
  - fr/eval/questions.jsonl
  - en/eval/questions.jsonl
  - en/eval/questions_hard.jsonl
Affiche combien de questions visent une page présente dans l'entraînement, puis écrit
fr/data_derived/pairs_ft_propre.jsonl sans ces pages (l'original n'est pas modifié).

Lancement (depuis la racine du projet) : python fr/src/filtrer_paires_fr.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAIRES = ROOT / "fr" / "data_derived" / "pairs_ft.jsonl"
SORTIE = ROOT / "fr" / "data_derived" / "pairs_ft_propre.jsonl"

# fichier d'évaluation -> nom du champ qui contient la page attendue
EVALS = {
    "fr/eval/questions.jsonl": "page_ou_section_attendue",
    "en/eval/questions.jsonl": "page_attendue",
    "en/eval/questions_hard.jsonl": "page_attendue",
}


def lire(chemin):
    return [
        json.loads(ligne)
        for ligne in chemin.read_text(encoding="utf-8").splitlines()
        if ligne.strip()
    ]


def en_liste(valeur):
    return valeur if isinstance(valeur, list) else [valeur]


def nb_questions(paire):
    q = paire.get("questions", [])
    return len(q) if isinstance(q, list) else 1


def main():
    paires = lire(PAIRES)
    dans_train = {(str(p["doc_id"]), str(p["page"])) for p in paires}
    interdites = set()

    print(
        f"Paires d'entraînement : {len(paires)} passages, "
        f"{sum(nb_questions(p) for p in paires)} questions\n"
    )

    for nom, champ in EVALS.items():
        chemin = ROOT / nom
        if not chemin.exists():
            print(f"{nom} : fichier absent, ignoré")
            continue

        def cibles(q):
            return {
                (str(d), str(pg))
                for d in en_liste(q["doc_id_attendu"])
                for pg in en_liste(q[champ])
            }

        questions = lire(chemin)
        fuites = sum(1 for q in questions if cibles(q) & dans_train)
        print(
            f"{nom} : {fuites} questions sur {len(questions)} visent une page "
            f"présente dans l'entraînement"
        )
        for q in questions:
            interdites |= cibles(q)

    propres = [
        p for p in paires if (str(p["doc_id"]), str(p["page"])) not in interdites
    ]
    total_q = sum(nb_questions(p) for p in propres)

    SORTIE.write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in propres),
        encoding="utf-8",
    )

    print(f"\nPages exclues : {len(interdites)}")
    print(f"Après nettoyage : {len(propres)} passages, {total_q} questions")
    print(f"Fichier écrit : {SORTIE}")
    if total_q < 100:
        print(
            "ATTENTION : moins de 100 questions, l'entraînement refusera de démarrer."
        )


if __name__ == "__main__":
    main()
