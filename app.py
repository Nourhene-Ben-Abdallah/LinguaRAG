"""Interface Streamlit pour LinguaRAG : pipelines français, anglais (bge-m3) et arabe (e5 fine-tuné).

À placer à la racine du repo : LinguaRAG/app.py
Lancement : python -m streamlit run app.py

L'encodeur et la collection du pipeline français viennent de fr/src/qdrant_store.py
(variables FR_EMBED_MODEL et FR_COLLECTION, dans fr/.env ou dans les secrets de l'hébergeur).
"""

import html
import os
import re
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
# ar/ s'importe comme package (ar.src...), fr/src comme modules à plat (from generate import ...)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "fr" / "src"))

st.set_page_config(
    page_title="LinguaRAG",
    page_icon="📚",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Tajawal:wght@400;500;700&display=swap');

    :root {
        --accent: #0E7C86;
        --accent-2: #14B8A6;
        --accent-soft: rgba(20, 184, 166, 0.14);
        --border: rgba(128, 128, 128, 0.25);
        --card: rgba(128, 128, 128, 0.07);
    }

    html, body, .stApp, .stMarkdown, .stButton button, .stChatInput textarea,
    section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p {
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    .block-container { padding-top: 2rem; padding-bottom: 5rem; max-width: 820px; }
    #MainMenu, footer, .stDeployButton { visibility: hidden; }
    div[data-testid="stChatInput"] { border-radius: 14px; }
    div[data-testid="stChatInput"]:focus-within { border-color: var(--accent-2); }

    /* ----- Bandeau d'en-tête ----- */
    .hero {
        background: linear-gradient(135deg, #0B5F68 0%, #0E7C86 55%, #14B8A6 100%);
        color: #fff;
        border-radius: 18px;
        padding: 1.6rem 1.8rem 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(14, 124, 134, 0.25);
    }
    .hero, .hero h1, .hero p, .hero span { color: #fff !important; }
    .hero h1 { margin: 0; font-size: 2rem; font-weight: 700; padding: 0; }
    .hero h1 a { display: none; }
    .hero p { margin: .45rem 0 .9rem 0; opacity: .92; font-size: .98rem; line-height: 1.5; }
    .hero .chips { display: flex; flex-wrap: wrap; gap: .4rem; }
    .hero .chip-h {
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.35);
        border-radius: 999px;
        padding: .18rem .7rem;
        font-size: .76rem;
        font-weight: 500;
        backdrop-filter: blur(4px);
    }

    /* ----- Texte arabe ----- */
    .rtl {
        direction: rtl;
        text-align: right;
        font-family: 'Tajawal', 'Segoe UI', Tahoma, sans-serif;
        font-size: 1.1rem;
        line-height: 1.9;
    }

    /* ----- Pastilles (sources, durée) ----- */
    .chips-row { display: flex; flex-wrap: wrap; gap: .4rem; margin: .5rem 0 .2rem 0; align-items: center; }
    .chips-label { font-size: .78rem; font-weight: 600; opacity: .7; margin-right: .2rem; }
    .chip {
        display: inline-flex; align-items: center; gap: .3rem;
        background: var(--accent-soft);
        border: 1px solid rgba(20, 184, 166, 0.35);
        border-radius: 999px;
        padding: .15rem .65rem;
        font-size: .76rem;
        font-weight: 500;
    }
    .chip.neutre { background: var(--card); border-color: var(--border); }
    .chip.vide { background: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.4); }

    /* ----- Cartes de passages ----- */
    .passage {
        background: var(--card);
        border: 1px solid var(--border);
        border-left: 4px solid var(--accent-2);
        border-radius: 10px;
        padding: .7rem .9rem;
        margin-bottom: .6rem;
    }
    .passage-head { display: flex; align-items: center; gap: .5rem; flex-wrap: wrap; margin-bottom: .35rem; }
    .passage .rang {
        background: var(--accent); color: #fff; font-weight: 700; font-size: .72rem;
        border-radius: 50%; width: 1.4rem; height: 1.4rem;
        display: inline-flex; align-items: center; justify-content: center;
    }
    .passage .doc { font-weight: 600; font-size: .85rem; }
    .passage .score { margin-left: auto; font-size: .76rem; opacity: .75; font-variant-numeric: tabular-nums; }
    .passage .bar { height: 4px; background: var(--border); border-radius: 4px; margin-bottom: .5rem; overflow: hidden; }
    .passage .bar > div { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent-2)); border-radius: 4px; }
    .passage .texte { font-size: .86rem; line-height: 1.55; opacity: .88; }

    /* ----- Questions préparées ----- */
    div[data-testid="stExpander"] { border-radius: 12px; border: 1px solid var(--border); }
    .stButton > button {
        border-radius: 10px;
        border: 1px solid var(--border);
        font-size: .85rem;
        text-align: left;
        transition: all .15s ease;
    }
    .stButton > button:hover {
        border-color: var(--accent-2);
        color: var(--accent);
        transform: translateY(-1px);
        box-shadow: 0 3px 10px rgba(20, 184, 166, 0.18);
    }

    /* ----- Messages ----- */
    div[data-testid="stChatMessage"] { border-radius: 14px; padding: .9rem 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Clés et configuration
# ---------------------------------------------------------------------------

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / "fr" / ".env")
    load_dotenv(ROOT / "ar" / ".env")
except ImportError:
    pass


def charger_secrets():
    """Sur l'hébergeur, les clés viennent des secrets ; en local, de fr/.env et ar/.env."""
    try:
        for cle in (
            "GROQ_API_KEY", "LLM_API_KEY", "QDRANT_URL", "QDRANT_API_KEY",
            "FR_EMBED_MODEL", "FR_COLLECTION", "HF_TOKEN",
        ):
            if cle in st.secrets:
                os.environ[cle] = st.secrets[cle]
    except Exception:
        pass
    # fr lit GROQ_API_KEY, ar lit LLM_API_KEY : même clé sous les deux noms
    if os.environ.get("GROQ_API_KEY") and not os.environ.get("LLM_API_KEY"):
        os.environ["LLM_API_KEY"] = os.environ["GROQ_API_KEY"]
    if os.environ.get("LLM_API_KEY") and not os.environ.get("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = os.environ["LLM_API_KEY"]
    # Base Qdrant locale pour ar si elle existe et qu'aucun serveur n'est configuré
    if not os.environ.get("QDRANT_URL") and "QDRANT_LOCAL" not in os.environ:
        if (ROOT / "ar" / "data_derived" / "qdrant_db").exists():
            os.environ["QDRANT_LOCAL"] = "1"


charger_secrets()

# Encodeur et collection réellement utilisés par le pipeline fr (pour la légende).
# Lus après charger_secrets() : FR_EMBED_MODEL doit déjà être dans l'environnement.
try:
    from qdrant_store import COLLECTION_NAME as FR_COLLECTION_NAME
    from qdrant_store import MODEL_NAME as FR_MODEL_NAME
except Exception:  # noqa: BLE001 : la légende retombe sur des valeurs par défaut
    FR_COLLECTION_NAME = "docs_fr"
    FR_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
FR_MODEL_COURT = Path(str(FR_MODEL_NAME).replace("\\", "/")).name


def lire_modele_llm():
    """Modèle de génération : llm_model de ar/configs/config.yaml, sinon la valeur par défaut du code."""
    defaut = "openai/gpt-oss-120b"
    try:
        import yaml

        with open(ROOT / "ar" / "configs" / "config.yaml", encoding="utf-8") as f:
            return (yaml.safe_load(f) or {}).get("llm_model", defaut)
    except Exception:  # noqa: BLE001
        return defaut


LLM_MODEL = lire_modele_llm()

RERANKER_V2 = ROOT / "fr" / "models" / "cross_encoder_finetuned_v2"
RERANKER_NOM = (
    "cross-encoder fine-tuné v2"
    if RERANKER_V2.exists()
    else "mmarco-mMiniLMv2-L12-H384-v1"
)

# ---------------------------------------------------------------------------
# Textes d'interface et questions préparées
# ---------------------------------------------------------------------------

MODES = {
    "fr": "🇫🇷 Français",
    "en": "🇬🇧 English",
    "ar": "🇹🇳 العربية",
}

LIBELLES = {
    "fr": {
        "titre": "LinguaRAG",
        "legende": (
            "Assistant documentaire en santé publique (fiches OMS). "
            "Pose une question : la réponse est générée à partir des passages retrouvés, "
            "avec les sources citées."
        ),
        "placeholder": "Pose ta question sur les documents…",
        "preparees": "💡 Questions préparées",
        "spinner": "Recherche et génération en cours…",
        "sources": "Sources",
        "aucune_source": "Aucune source citée dans la réponse",
        "passages": "Passages retrouvés",
        "page": "p.",
        "secondes": "s",
    },
    "en": {
        "titre": "LinguaRAG",
        "legende": (
            "Public-health document assistant (WHO fact sheets). "
            "Ask a question: the answer is generated from the retrieved passages, "
            "with sources cited."
        ),
        "placeholder": "Ask a question about the documents…",
        "preparees": "💡 Suggested questions",
        "spinner": "Searching and generating…",
        "sources": "Sources",
        "aucune_source": "No source cited in the answer",
        "passages": "Retrieved passages",
        "page": "§",
        "secondes": "s",
    },
    "ar": {
        "titre": "LinguaRAG — مساعد الوثائق الصحية",
        "legende": (
            "مساعد للوثائق الصحية (صحائف منظمة الصحة العالمية). "
            "اطرح سؤالك وستُولَّد الإجابة من المقاطع المسترجعة مع ذكر المصادر."
        ),
        "placeholder": "اطرح سؤالك عن الوثائق…",
        "preparees": "💡 أسئلة جاهزة",
        "spinner": "جارٍ البحث وتوليد الإجابة…",
        "sources": "المصادر",
        "aucune_source": "لا توجد مصادر مذكورة في الإجابة",
        "passages": "المقاطع المسترجعة",
        "page": "ص.",
        "secondes": "ث",
    },
}

QUESTIONS = {
    "fr": [
        "Quels sont les symptômes du diabète ?",
        "Quels sont les facteurs de risque de l'hypertension ?",
        "Comment se transmet la tuberculose ?",
        "Quelles sont les causes de l'obésité et du surpoids ?",
        "Quels sont les effets du tabac sur la santé ?",
        "Quelles sont les principales maladies non transmissibles ?",
        
    ],
    "en": [
        "What are the main symptoms of tuberculosis?",
        "Which antibiotics are most commonly used to treat tuberculosis?",
        "At what blood pressure level is hypertension defined?",
        "What are the risk factors for high blood pressure?",
        "How does WHO define obesity in adults using BMI?",
        "What causes obesity and overweight?",
        "What share of total daily energy intake should free sugars stay under?",
        "What percentage of the world's adults are physically inactive?",
        "What is the MPOWER programme that WHO introduced in 2007?",
        "How many deaths were attributed to alcohol consumption in 2019?",
        "What global target for salt intake did the World Health Assembly set in 2013?",
        "What is the best treatment for the flu? (out of corpus)",
    ],
    "ar": [
        "ما هي أعراض مرض السكري؟",
        "ما هي عوامل خطر الإصابة بارتفاع ضغط الدم؟",
        "كيف ينتقل مرض السل؟",
        "ما هي أسباب السمنة وزيادة الوزن؟",
        "ما هي مخاطر استهلاك الكحول على الصحة؟",
        "كم ينبغي أن يتناول البالغ من الملح يوميًا؟",
        "ما مقدار النشاط البدني الموصى به للبالغين؟",
        "ما هو أفضل علاج للإنفلونزا؟ (خارج الوثائق)",
    ],
}

ARABE = re.compile(r"[\u0600-\u06FF]")
# annotation affichée sur le bouton mais jamais envoyée dans la question
ANNOTATION = re.compile(r"\s*\((hors corpus|out of corpus|خارج الوثائق)\)\s*$")

# ---------------------------------------------------------------------------
# Chargement des pipelines (une seule fois grâce à cache_resource)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Chargement du pipeline français…")
def charger_fr():
    """Recherche hybride + reranking du pipeline fr, génération avec le même format que ar
    (réponse courte en texte brut, citations (document, p.N) dans le texte)."""
    from ar.src.generate import answer
    from rerank import MODEL_BASE, MODEL_FINETUNED_V2, search_reranked

    # reranker fine-tuné s'il est présent, sinon reranker standard
    modele = "v2" if Path(MODEL_FINETUNED_V2).exists() else "base"
    nom_reranker = (
        "cross-encoder fine-tuné v2" if modele == "v2" else Path(MODEL_BASE).name
    )

    def rechercher(question, k, langue):
        return search_reranked(
            question, k=k, candidats=30, langue=langue, modele_type=modele
        )

    return rechercher, answer, nom_reranker


@st.cache_resource(show_spinner="Loading the English pipeline (bge-m3)…")
def charger_en():
    """Pipeline anglais (en/) : recherche dense bge-m3 dans Qdrant (Docker), génération Groq.

    On refait ici la génération de en/src/generate.py pour réutiliser les passages déjà
    cherchés (affichage) et pour pouvoir filtrer par langue ; prompt et modèle sont ceux d'en/.
    """
    # en/.env définit QDRANT_URL (Docker) : en/ ne s'en sert pas (il lit qdrant_url dans sa
    # config), mais ça perturberait le pipeline arabe, d'où la restauration plus bas.
    qdrant_url_avant = os.environ.get("QDRANT_URL")
    from en.src.generate import (
        SYSTEM_PROMPT,
        _build_context,
        _extract_citations,
        _get_llm_client,
    )
    from en.src.index import COLLECTION, embed, get_client
    from en.src.ingest import load_config
    from en.src.retrieve import search as search_dense

    if qdrant_url_avant is None:
        os.environ.pop("QDRANT_URL", None)
    else:
        os.environ["QDRANT_URL"] = qdrant_url_avant

    cfg = load_config()
    embed(["warm-up"], cfg)  # charge bge-m3 maintenant (le 1er appel télécharge ~2 Go)
    get_client(cfg).get_collection(COLLECTION)  # échoue ici si Docker/Qdrant est éteint

    def rechercher(question, k, langue):
        return search_dense(
            question, k=k, langue=langue, strategie=cfg["strategie_generation"]
        )

    def repondre(question, k, passages):
        completion = _get_llm_client().chat.completions.create(
            model=cfg["llm_model"],
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Passages:\n{_build_context(passages)}\n\nQuestion: {question}",
                },
            ],
        )
        texte = completion.choices[0].message.content.strip()
        return {"reponse": texte, "citations": _extract_citations(texte, passages)}

    return rechercher, repondre


@st.cache_resource(show_spinner="Chargement du modèle arabe fine-tuné…")
def charger_ar():
    # Modèle e5 fine-tuné et collection docs_ar_e5ft
    os.environ["RAG_VARIANTE"] = "ft"
    from ar.src.generate import answer
    from ar.src.retrieve import _resources, search

    _resources()  # charge config, client Qdrant et modèle d'embeddings
    return search, answer


# ---------------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------------

@st.cache_resource
def _pipeline_actif():
    """Retient quel pipeline est chargé en mémoire (un seul à la fois, pour 8 Go de RAM)."""
    return {"mode": None}


def liberer_memoire():
    """Décharge les modèles et clients Qdrant des pipelines : vide les caches Streamlit et
    retire de sys.modules tout ce qui vient de fr/, ar/ et en/ (ils seront réimportés au besoin)."""
    import gc

    st.cache_resource.clear()
    racines = tuple(str(ROOT / d) + os.sep for d in ("fr", "ar", "en"))
    for nom, mod in list(sys.modules.items()):
        chemins = []
        try:  # certains modules (ex. torch.ops) ont un __path__ qui n'est pas itérable
            fichier = getattr(mod, "__file__", None)
            if isinstance(fichier, str):
                chemins.append(fichier)
            chemins += [str(c) for c in list(getattr(mod, "__path__", None) or [])]
        except Exception:  # noqa: BLE001
            pass
        if any((c + os.sep).startswith(racines) for c in chemins):
            del sys.modules[nom]
    gc.collect()
    # Ferme explicitement tous les clients Qdrant encore vivants : même si une référence cachée
    # (traceback, cache...) les retient en mémoire, la base locale est ainsi déverrouillée.
    try:
        from qdrant_client import QdrantClient

        for obj in gc.get_objects():
            try:
                if isinstance(obj, QdrantClient):
                    obj.close()
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    gc.collect()


_messages = st.session_state.setdefault("messages", {})
for _m in MODES:
    _messages.setdefault(_m, [])

with st.sidebar:
    st.markdown("### ⚙️ Paramètres")
    mode = st.radio(
        "Pipeline",
        options=list(MODES),
        format_func=lambda m: MODES[m],
    )
    choix_langue = st.selectbox(
        "Langue des documents", ["Auto", "Toutes", "fr", "en", "ar"],
        help=(
            "Auto et Toutes : tous les documents (le reranker trie, même en translingue) ; "
            "fr, en, ar : limite la recherche aux documents d'une langue."
        ),
    )
    k = st.slider(
        "Nombre de passages utilisés (k)", 1, 10, 5,
        help="Au-delà de 10, la requête dépasse la limite de tokens par minute de Groq (offre gratuite).",
    )

    if not os.environ.get("LLM_API_KEY"):
        st.info("Pas de clé LLM détectée : le pipeline arabe répond en mode extractif (passages bruts).")
    if st.button("🗑️ Effacer la conversation", use_container_width=True):
        st.session_state.messages[mode] = []
        st.rerun()

L = LIBELLES[mode]
LANG_UI = "en" if mode == "en" else "fr"  # libellés des sources/passages hors arabe
historique = st.session_state.messages[mode]

# ---------------------------------------------------------------------------
# Chargement du pipeline choisi
# ---------------------------------------------------------------------------

def charger_avec_reprise(charger):
    """Charge un pipeline ; si la base Qdrant locale est déjà verrouillée par un client resté en
    mémoire dans cette session (chargement raté juste avant), libère tout puis réessaie une fois."""
    verrou = False
    try:
        return charger()
    except RuntimeError as e:
        if "already accessed" not in str(e):
            raise
        verrou = True
    if verrou:  # hors du except : l'exception (et le client qu'elle retient) peut être libérée
        liberer_memoire()
        _pipeline_actif()["mode"] = mode
        return charger()


_actif = _pipeline_actif()
if _actif["mode"] not in (None, mode):
    liberer_memoire()  # on change de pipeline : on libère l'ancien avant de charger le nouveau
    _actif = _pipeline_actif()
_actif["mode"] = mode

nom_reranker = None
try:
    if mode == "fr":
        search_fr, answer_fr, nom_reranker = charger_avec_reprise(charger_fr)
    elif mode == "en":
        search_en, answer_en = charger_avec_reprise(charger_en)
    else:
        search_ar, answer_ar = charger_avec_reprise(charger_ar)
except Exception as e:
    if mode == "fr":
        st.error(
            "Impossible de charger le pipeline français. Vérifie que l'index Qdrant "
            f"(fr/data_derived/qdrant_db) contient la collection {FR_COLLECTION_NAME} "
            "(construite avec le même encodeur : python fr/src/index.py) "
            "et que les dépendances sont installées. Si l'erreur dit « already accessed by "
            "another instance », une autre session Streamlit ou un script Python tient la base : "
            "ferme-les (tasklist | findstr /i python), puis relance."
        )
    elif mode == "en":
        st.error(
            "Could not load the English pipeline. Check that Docker is running with Qdrant "
            "(docker run -d --name qdrant -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant), "
            "that the docs_en collection exists (python -m en.src.ingest, then python -m en.src.index) "
            "and that en/.env contains GROQ_API_KEY."
        )
    else:
        st.error(
            "Impossible de charger le pipeline arabe. Vérifie que le modèle ar/models/e5_ft existe, "
            "que Qdrant est joignable (serveur sur le port 6333, ou base locale avec QDRANT_LOCAL=1) "
            "et que la collection docs_ar_e5ft est construite "
            "(set RAG_VARIANTE=ft puis python -m ar.src.index)."
        )
    st.exception(e)
    st.stop()

# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------


def afficher_entete():
    if mode == "ar":
        puces = ["e5 fine-tuné", "recherche dense", "Groq"]
    elif mode == "en":
        puces = ["bge-m3", "dense search", "Groq"]
    else:
        puces = ["BM25 + dense", f"reranker : {nom_reranker}", "Groq"]
    puces_html = "".join(f'<span class="chip-h">{html.escape(p)}</span>' for p in puces)
    classe = ' class="rtl"' if mode == "ar" else ""
    st.markdown(
        f'<div class="hero"{classe}><h1>📚 {html.escape(L["titre"])}</h1>'
        f'<p>{html.escape(L["legende"])}</p>'
        f'<div class="chips">{puces_html}</div></div>',
        unsafe_allow_html=True,
    )


afficher_entete()


def afficher_texte(texte, rtl):
    if rtl:
        corps = html.escape(texte).replace("\n", "<br>")
        st.markdown(f'<div class="rtl">{corps}</div>', unsafe_allow_html=True)
    else:
        st.markdown(texte)


def afficher_citations(citations, rtl):
    lib = LIBELLES["ar" if rtl else LANG_UI]
    if not citations:
        st.markdown(
            f'<div class="chips-row"><span class="chip vide">⚠️ {lib["aucune_source"]}</span></div>',
            unsafe_allow_html=True,
        )
        return
    puces = []
    vus = set()
    for c in citations:
        cle = (c.get("source"), c["doc_id"], c["page_ou_section"])
        if cle in vus:
            continue
        vus.add(cle)
        prefixe = f"[{html.escape(str(c['source']))}] " if "source" in c else ""
        puces.append(
            f'<span class="chip">📄 {prefixe}{html.escape(str(c["doc_id"]))} · '
            f'{lib["page"]} {html.escape(str(c["page_ou_section"]))}</span>'
        )
    st.markdown(
        f'<div class="chips-row"><span class="chips-label">{lib["sources"]} ({len(puces)})</span>'
        + "".join(puces)
        + "</div>",
        unsafe_allow_html=True,
    )


def resumer_passages(passages):
    """Garde ce qu'il faut pour réafficher les passages dans l'historique."""
    resume = []
    for p in passages or []:
        score = p.get("score_rerank", p.get("score"))
        resume.append(
            {
                "doc_id": p.get("doc_id", "?"),
                "page": p.get("page_ou_section", "?"),
                "score": float(score) if isinstance(score, (int, float)) else None,
                "texte": (
                    lambda t: t[:400] + ("…" if len(t) > 400 else "")
                )(" ".join(str(p.get("texte", "")).split())),
            }
        )
    return resume


def afficher_passages(passages, rtl):
    if not passages:
        return
    lib = LIBELLES["ar" if rtl else LANG_UI]
    scores = [p["score"] for p in passages if p.get("score") is not None]
    smin, smax = (min(scores), max(scores)) if scores else (0.0, 0.0)
    with st.expander(f"🔎 {lib['passages']} ({len(passages)})"):
        for i, p in enumerate(passages, start=1):
            score_txt, barre = "", ""
            if p.get("score") is not None:
                rel = (p["score"] - smin) / (smax - smin) if smax > smin else 1.0
                largeur = max(6, round(rel * 100))
                score_txt = f'<span class="score">score {p["score"]:.2f}</span>'
                barre = f'<div class="bar"><div style="width:{largeur}%"></div></div>'
            classe = "texte rtl" if ARABE.search(p["texte"]) else "texte"
            st.markdown(
                f'<div class="passage"><div class="passage-head">'
                f'<span class="rang">{i}</span>'
                f'<span class="doc">{html.escape(str(p["doc_id"]))}</span>'
                f'<span class="chip neutre">{lib["page"]} {html.escape(str(p["page"]))}</span>'
                f"{score_txt}</div>{barre}"
                f'<div class="{classe}">{html.escape(p["texte"])}</div></div>',
                unsafe_allow_html=True,
            )


def afficher_duree(duree, rtl):
    if duree is not None:
        lib = LIBELLES["ar" if rtl else LANG_UI]
        st.markdown(
            f'<div class="chips-row"><span class="chip neutre">⏱ {duree:.1f} {lib["secondes"]}</span></div>',
            unsafe_allow_html=True,
        )


def choisir(question_preparee):
    st.session_state["question_preparee"] = question_preparee


with st.expander(L["preparees"], expanded=not historique):
    colonnes = st.columns(2)
    for i, q in enumerate(QUESTIONS[mode]):
        colonnes[i % 2].button(
            q,
            key=f"qp_{mode}_{i}",
            on_click=choisir,
            args=(ANNOTATION.sub("", q),),
            use_container_width=True,
        )

for m in historique:
    with st.chat_message(m["role"], avatar="🧑‍💻" if m["role"] == "user" else "📚"):
        afficher_texte(m["content"], m.get("rtl", False))
        if m["role"] == "assistant":
            afficher_citations(m.get("citations", []), m.get("rtl", False))
            afficher_passages(m.get("passages", []), m.get("rtl", False))
            afficher_duree(m.get("duree"), m.get("rtl", False))

# ---------------------------------------------------------------------------
# Nouvelle question (saisie ou question préparée)
# ---------------------------------------------------------------------------

question = st.chat_input(L["placeholder"])
if st.session_state.get("question_preparee"):
    question = st.session_state.pop("question_preparee")

if question:
    rtl = mode == "ar" or bool(ARABE.search(question))
    # Auto = pas de filtre : le reranker trie, y compris en translingue
    langue = None if choix_langue in ("Auto", "Toutes") else choix_langue
    historique.append({"role": "user", "content": question, "rtl": rtl})
    with st.chat_message("user", avatar="🧑‍💻"):
        afficher_texte(question, rtl)

    with st.chat_message("assistant", avatar="📚"):
        try:
            debut = time.perf_counter()
            with st.spinner(L["spinner"]):
                if mode == "fr":
                    passages = search_fr(question, k, langue)
                    resultat = answer_fr(question, k=k, passages=passages)
                elif mode == "en":
                    passages = search_en(question, k, langue)
                    resultat = answer_en(question, k, passages)
                else:
                    passages = search_ar(question, k=k, langue=langue)
                    resultat = answer_ar(question, k=k, passages=passages)
            duree = time.perf_counter() - debut
            texte = resultat["reponse"]
            citations = resultat["citations"]
            resume = resumer_passages(passages)
            afficher_texte(texte, rtl)
            afficher_citations(citations, rtl)
            afficher_passages(resume, rtl)
            afficher_duree(duree, rtl)
            historique.append(
                {
                    "role": "assistant",
                    "content": texte,
                    "citations": citations,
                    "passages": resume,
                    "duree": duree,
                    "rtl": rtl,
                }
            )
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            msg = str(e)
            if "rate_limit_exceeded" in msg or "413" in msg or "429" in msg:
                st.error(
                    "Limite de tokens Groq atteinte (offre gratuite, par minute). "
                    "Baisse k (5 suffit), ou attends une minute avant de reposer une question."
                )
            else:
                st.error(f"Erreur pendant la génération : {e}")