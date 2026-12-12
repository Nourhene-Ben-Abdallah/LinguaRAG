"""Téléverse les modèles fine-tunés de LinguaRAG (fr et ar) sur Hugging Face.

Usage (depuis la racine du dépôt) :
    huggingface-cli login            # une fois, avec un jeton "Write"
    python upload_models_hf.py --user TON_USER            # fr + ar, dépôts privés
    python upload_models_hf.py --user TON_USER --only fr  # un seul modèle
    python upload_models_hf.py --user TON_USER --public   # dépôts publics

Seuls les fichiers nécessaires à l'inférence sont envoyés (pas de checkpoints).
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi

MODELES = {
    "fr": {
        "dossier": Path("fr/models/e5_fr_ft"),
        "repo": "lingua-rag-e5-fr-ft",
        "carte": (
            "# lingua-rag-e5-fr-ft\n\n"
            "Encodeur e5 fine-tuné pour le projet LinguaRAG (tranche `fr/`, "
            "questions en français, santé publique OMS).\n\n"
            "- Modèle de départ : *à compléter*\n"
            "- Données d'entraînement : *à compléter*\n"
            "- Hyperparamètres : *à compléter*\n"
            "- Usage : encodeur dense de la recherche hybride BM25 + dense "
            "(collection `docs_fr_ft`).\n"
        ),
    },
    "ar": {
        "dossier": Path("ar/models/e5_ft"),
        "repo": "lingua-rag-e5-ar-ft",
        "carte": (
            "# lingua-rag-e5-ar-ft\n\n"
            "`intfloat/multilingual-e5-base` fine-tuné pour le projet LinguaRAG "
            "(tranche `ar/`, questions en arabe, santé publique OMS).\n\n"
            "- Données : 392 paires question arabe -> passage (générées par LLM, "
            "toutes langues du corpus)\n"
            "- Perte contrastive, 2 époques, batch 8, lr 2e-5, graine 42\n"
            "- Préfixes obligatoires : `query: ` et `passage: `\n"
        ),
    },
}

FICHIERS_UTILES = [
    "model.safetensors",
    "config.json",
    "tokenizer*",
    "sentencepiece*",
    "special_tokens_map.json",
    "modules.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
    "1_Pooling/*",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", required=True, help="nom d'utilisateur Hugging Face")
    parser.add_argument("--only", choices=["fr", "ar"], help="un seul modèle")
    parser.add_argument("--public", action="store_true", help="dépôts publics")
    args = parser.parse_args()

    api = HfApi()
    for cle, m in MODELES.items():
        if args.only and args.only != cle:
            continue
        if not m["dossier"].is_dir():
            print(f"[{cle}] dossier introuvable : {m['dossier']}, ignoré")
            continue

        repo_id = f"{args.user}/{m['repo']}"
        api.create_repo(repo_id, repo_type="model", private=not args.public, exist_ok=True)

        readme = m["dossier"] / "README.md"
        if not readme.exists():
            readme.write_text(m["carte"], encoding="utf-8")

        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(m["dossier"]),
            allow_patterns=FICHIERS_UTILES + ["README.md"],
        )
        print(f"[{cle}] envoyé : https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
