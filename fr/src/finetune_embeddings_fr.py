"""Fine-tuning d'embeddings pour les questions en français (adapté de ar/src/finetune.py).

À placer dans fr/src/finetune_embeddings_fr.py. Trois étapes, indépendantes :

    python fr/src/finetune_embeddings_fr.py pairs   # génère les paires avec Groq (reprenable)
    python fr/src/finetune_embeddings_fr.py train   # entraîne (GPU conseillé : Kaggle)
    python fr/src/finetune_embeddings_fr.py eval    # compare 3 modèles sur les 20 questions

Différences avec la version arabe :
- les questions sont en français, mais les passages sont dans les 3 langues ;
- 2 questions par passage français, 1 par passage en/ar, pour que la même langue ne soit pas
  écrasée par le translingue (ar : environ 2/3 des paires étaient translingues) ;
- un lot ne contient jamais deux passages de la même page (faux négatifs) ;
- l'évaluation est autonome (numpy, sans Qdrant) et compare MiniLM, e5-base et e5-base fine-tuné
  sur la recherche dense seule. Elle n'écrase pas results.json.

Variable LINGUARAG_ROOT : racine du projet (utile sur Kaggle).
"""

import gc
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("LINGUARAG_ROOT", Path(__file__).resolve().parents[2]))
CHUNKS = ROOT / "fr" / "data_derived" / "chunks.json"
QUESTIONS = ROOT / "fr" / "eval" / "questions.jsonl"
PAIRS = ROOT / "fr" / "data_derived" / "pairs_ft.jsonl"
MODEL_DIR = ROOT / "fr" / "models" / "e5_fr_ft"
MARQUEUR = MODEL_DIR / "ENTRAINE.ok"
RESULTATS = ROOT / "fr" / "results" / "embeddings_comparison.json"

BASE_FT = "intfloat/multilingual-e5-base"
MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = "openai/gpt-oss-120b"

HP = {
    "epochs": 2,
    "batch_size": 8,
    "lr": 2e-5,
    "scale": 20.0,
    "max_seq_length": 256,  # les passages français font 800 caractères
    "pause": 5.5,  # secondes entre deux appels : limite de 8000 tokens/minute chez Groq
    "graine": 42,
}


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------


def lire_chunks() -> list[dict]:
    return json.loads(CHUNKS.read_text(encoding="utf-8"))


def lire_questions() -> list[dict]:
    out = []
    for ligne in QUESTIONS.read_text(encoding="utf-8").splitlines():
        if not ligne.strip():
            continue
        q = json.loads(ligne)
        try:
            doc = q.get("doc_id_attendu") or q["doc_id"]
            page = q.get(
                "page_attendue",
                q.get("page_ou_section_attendue", q.get("page_ou_section")),
            )
            out.append(
                {
                    "question": q["question"],
                    "type": q["type"],
                    "doc": doc,
                    "page": str(page),
                }
            )
        except KeyError:
            raise SystemExit(f"Clés inattendues dans {QUESTIONS.name} : {sorted(q)}")
    return out


def _cle(texte: str) -> str:
    return hashlib.sha1(texte.encode("utf-8")).hexdigest()[:16]


def lire_paires() -> dict:
    paires = {}
    if PAIRS.exists():
        for ligne in PAIRS.read_text(encoding="utf-8").splitlines():
            if ligne.strip():
                p = json.loads(ligne)
                paires[p["cle"]] = p
    return paires


# ---------------------------------------------------------------------------
# Étape 1 : génération des paires
# ---------------------------------------------------------------------------


def _parser_questions(texte: str, n: int) -> list[str]:
    questions = []
    for ligne in texte.splitlines():
        ligne = re.sub(r"^[\s\-\*\d\.\)]+", "", ligne).strip().strip('"«»')
        if len(ligne) > 10:
            questions.append(ligne)
    return questions[:n]


def generer_paires() -> None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / "fr" / ".env")
    load_dotenv(ROOT / "ar" / ".env")
    cle_api = (
        os.environ.get("GROQ_API_KEY") or os.environ.get("LLM_API_KEY") or ""
    ).strip()
    if not cle_api:
        raise SystemExit("GROQ_API_KEY manquante dans fr/.env")
    from groq import Groq

    client = Groq(api_key=cle_api)
    deja = lire_paires()
    # Pas de fuite : on exclut les pages utilisées par les questions d'évaluation
    interdits = {(q["doc"], q["page"]) for q in lire_questions()}

    PAIRS.parent.mkdir(parents=True, exist_ok=True)
    nouveaux = 0
    with open(PAIRS, "a", encoding="utf-8") as f:
        for c in lire_chunks():
            texte = c["texte"].strip()
            cle = _cle(texte)
            if (c["doc_id"], str(c["page_ou_section"])) in interdits:
                continue
            if len(texte) < 80 or cle in deja:
                continue
            n = 2 if c["langue"] == "fr" else 1
            questions = []
            for tentative in range(3):
                try:
                    rep = client.chat.completions.create(
                        model=LLM_MODEL,
                        temperature=0.4,
                        max_completion_tokens=1024,
                        messages=[
                            {
                                "role": "user",
                                "content": (
                                    f"Passage :\n{texte[:1500]}\n\n"
                                    f"Écris {n} question(s) différente(s) en français, naturelle(s) "
                                    "et courte(s), auxquelles ce passage répond, même si le passage "
                                    "est dans une autre langue. Pas de réponse, pas de numéro, pas "
                                    "de guillemets. Une question par ligne, rien d'autre."
                                ),
                            }
                        ],
                    )
                    questions = _parser_questions(
                        rep.choices[0].message.content or "", n
                    )
                    break
                except Exception as e:  # noqa: BLE001 (limite de débit, réseau...)
                    print("  retry :", type(e).__name__)
                    time.sleep(10 * (tentative + 1))
            if not questions:
                continue
            paire = {
                "cle": cle,
                "doc_id": c["doc_id"],
                "langue": c["langue"],
                "page": str(c["page_ou_section"]),
                "questions": questions,
                "texte": texte,
            }
            f.write(json.dumps(paire, ensure_ascii=False) + "\n")
            f.flush()
            deja[cle] = paire
            nouveaux += 1
            if nouveaux % 20 == 0:
                print(f"  {nouveaux} passages traités ({len(deja)} au total)")
            time.sleep(HP["pause"])
    nb_q = sum(len(p["questions"]) for p in deja.values())
    print(
        f"paires : {len(deja)} passages, {nb_q} questions ({nouveaux} nouveaux passages)"
    )


# ---------------------------------------------------------------------------
# Étape 2 : entraînement
# ---------------------------------------------------------------------------


def faire_lots(
    exemples: list[dict], taille: int, rng: random.Random
) -> list[list[dict]]:
    """Lots mélangés, sans deux exemples de la même page (ce seraient de faux négatifs)."""
    exemples = exemples[:]
    rng.shuffle(exemples)
    lots: list[list[dict]] = []
    for ex in exemples:
        cle_page = (ex["doc_id"], ex["page"])
        for lot in lots:
            if len(lot) < taille and all(
                (e["doc_id"], e["page"]) != cle_page for e in lot
            ):
                lot.append(ex)
                break
        else:
            lots.append([ex])
    return [lot for lot in lots if len(lot) >= 2]


def _vers_device(batch: dict, device) -> dict:
    import torch

    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def entrainer() -> None:
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer

    paires = list(lire_paires().values())
    exemples = [
        {"question": q, "texte": p["texte"], "doc_id": p["doc_id"], "page": p["page"]}
        for p in paires
        for q in p["questions"]
    ]
    if len(exemples) < 100:
        raise SystemExit(
            f"Trop peu de questions ({len(exemples)}) : lance d'abord « pairs »."
        )
    print(f"{len(exemples)} exemples d'entraînement")

    if MARQUEUR.exists():
        print(f"modèle déjà entraîné : supprime {MODEL_DIR} pour refaire")
        return
    libre = shutil.disk_usage(ROOT).free / 1e9
    if libre < 2.5:
        raise SystemExit(
            f"Espace disque insuffisant : {libre:.1f} Go libres, 2,5 Go requis"
        )

    rng = random.Random(HP["graine"])
    torch.manual_seed(HP["graine"])
    model = SentenceTransformer(BASE_FT)
    model.max_seq_length = HP["max_seq_length"]
    auto = model[0].auto_model
    try:
        auto.embeddings.word_embeddings.weight.requires_grad_(False)  # moins de mémoire
    except AttributeError:
        print("ATTENTION : table de mots non trouvée, elle n'est pas gelée")
    try:
        auto.gradient_checkpointing_enable()
    except (AttributeError, ValueError, RuntimeError) as e:
        print("checkpointing indisponible :", type(e).__name__)

    device = model.device
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=HP["lr"]
    )
    model.train()
    for ep in range(HP["epochs"]):
        pertes = []
        for lot in faire_lots(exemples, HP["batch_size"], rng):
            q = _vers_device(
                model.tokenize(["query: " + e["question"] for e in lot]), device
            )
            d = _vers_device(
                model.tokenize(["passage: " + e["texte"] for e in lot]), device
            )
            qe = F.normalize(model(q)["sentence_embedding"], dim=-1)
            de = F.normalize(model(d)["sentence_embedding"], dim=-1)
            scores = qe @ de.T * HP["scale"]
            perte = F.cross_entropy(scores, torch.arange(len(lot), device=device))
            opt.zero_grad()
            perte.backward()
            opt.step()
            pertes.append(perte.item())
        print(f"époque {ep + 1} : perte moyenne {sum(pertes) / len(pertes):.4f}")

    model.eval()
    shutil.rmtree(MODEL_DIR, ignore_errors=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_DIR))
    MARQUEUR.write_text(
        "ok", encoding="utf-8"
    )  # écrit seulement si la sauvegarde a réussi
    del model, opt
    gc.collect()
    print("modèle enregistré :", MODEL_DIR)


# ---------------------------------------------------------------------------
# Étape 3 : évaluation (recherche dense seule, sans BM25 ni reranker)
# ---------------------------------------------------------------------------


def _metriques(rangs: list) -> dict:
    n = len(rangs)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "recall@5": round(sum(1 for r in rangs if r and r <= 5) / n, 4),
        "recall@10": round(sum(1 for r in rangs if r and r <= 10) / n, 4),
        "mrr": round(sum(1 / r for r in rangs if r) / n, 4),
    }


def evaluer_modele(nom_modele: str, prefixes: bool, chunks, questions) -> dict:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(nom_modele)
    model.max_seq_length = HP["max_seq_length"]
    pq, pp = ("query: ", "passage: ") if prefixes else ("", "")
    vp = model.encode(
        [pp + c["texte"] for c in chunks], normalize_embeddings=True, batch_size=16
    )
    vq = model.encode(
        [pq + q["question"] for q in questions], normalize_embeddings=True
    )
    scores = vq @ vp.T
    rangs = {"total": [], "meme_langue": [], "translingue": []}
    for i, q in enumerate(questions):
        ordre = scores[i].argsort()[::-1][:10]
        rang = None
        for pos, j in enumerate(ordre, start=1):
            if (
                chunks[j]["doc_id"] == q["doc"]
                and str(chunks[j]["page_ou_section"]) == q["page"]
            ):
                rang = pos
                break
        rangs["total"].append(rang)
        rangs.setdefault(q["type"], []).append(rang)
    del model
    gc.collect()
    return {k: _metriques(v) for k, v in rangs.items()}


def evaluer() -> None:
    chunks, questions = lire_chunks(), lire_questions()
    print(f"{len(questions)} questions, {len(chunks)} passages")
    modeles = [
        ("minilm_base", MINILM, False),
        ("e5_base", BASE_FT, True),
    ]
    if MARQUEUR.exists():
        modeles.append(("e5_fine_tune", str(MODEL_DIR), True))
    else:
        print("e5 fine-tuné absent : lance « train » pour l'ajouter à la comparaison")

    resultats = {}
    for nom, chemin, prefixes in modeles:
        print(f"évaluation : {nom}")
        resultats[nom] = evaluer_modele(chemin, prefixes, chunks, questions)

    print("\n(recherche dense seule : ni BM25 ni reranker)")
    for groupe in ("total", "meme_langue", "translingue"):
        print(f"\n{groupe}")
        for nom, r in resultats.items():
            m = r.get(groupe, {})
            if m.get("n"):
                print(
                    f"  {nom:14s} R@5={m['recall@5']:.2f}  R@10={m['recall@10']:.2f}  "
                    f"MRR={m['mrr']:.3f}  (n={m['n']})"
                )
    RESULTATS.parent.mkdir(parents=True, exist_ok=True)
    RESULTATS.write_text(
        json.dumps(
            {
                "phase": "embeddings_dense_seule",
                "n_questions": len(questions),
                "modeles": resultats,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\nrésultats enregistrés :", RESULTATS)


if __name__ == "__main__":
    commande = sys.argv[1] if len(sys.argv) > 1 else ""
    if commande == "pairs":
        generer_paires()
    elif commande == "train":
        entrainer()
    elif commande == "eval":
        evaluer()
    else:
        print(__doc__)
