"""Interface Streamlit pour LinguaRAG : pipeline français et pipeline arabe (e5 fine-tuné).

À placer à la racine du repo : LinguaRAG/app.py
Lancement : python -m streamlit run app.py
"""

import html
import os
import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
# ar/ s'importe comme package (ar.src...), fr/src comme modules à plat (from generate import ...)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "fr" / "src"))

st.set_page_config(page_title="LinguaRAG", page_icon="📚", layout="centered")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700&display=swap');
    .rtl {
        direction: rtl;
        text-align: right;
        font-family: 'Tajawal', 'Segoe UI', Tahoma, sans-serif;
        font-size: 1.1rem;
        line-height: 1.9;
    }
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
        for cle in ("GROQ_API_KEY", "LLM_API_KEY", "QDRANT_URL", "QDRANT_API_KEY"):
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

# ---------------------------------------------------------------------------
# Textes d'interface et questions préparées
# ---------------------------------------------------------------------------

MODES = {
    "fr": "Français / English",
    "ar": "العربية",
}

LIBELLES = {
    "fr": {
        "titre": "📚 LinguaRAG",
        "legende": (
            "Assistant documentaire en santé publique (fiches OMS) : "
            "recherche hybride BM25 + dense, reranking, génération avec Groq."
        ),
        "placeholder": "Pose ta question sur les documents…",
        "preparees": "💡 Questions préparées",
        "spinner": "Recherche et génération en cours…",
        "sources": "Sources citées",
        "aucune_source": "Aucune source citée dans la réponse.",
        "page": "page",
    },
    "ar": {
        "titre": "📚 LinguaRAG — مساعد الوثائق الصحية",
        "legende": (
            "مساعد للوثائق الصحية (صحائف منظمة الصحة العالمية) : "
            "بحث دلالي بنموذج e5 مضبوط، ثم توليد الإجابة مع ذكر المصادر."
        ),
        "placeholder": "اطرح سؤالك عن الوثائق…",
        "preparees": "💡 أسئلة جاهزة",
        "spinner": "جارٍ البحث وتوليد الإجابة…",
        "sources": "المصادر المذكورة",
        "aucune_source": "لا توجد مصادر مذكورة في الإجابة.",
        "page": "صفحة",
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
        "What is the recommended amount of physical activity for adults?",
        "What are the main symptoms of tuberculosis?",
        "What are the risk factors for high blood pressure?",
        "What does a healthy diet include according to the WHO?",
        "What causes obesity and overweight?",
        "Quel est le meilleur traitement contre la grippe ? (hors corpus)",
    ],
    "ar": [
        "ما هي أعراض مرض السكري؟",
        "ما هي عوامل خطر الإصابة بارتفاع ضغط الدم؟",
        "كيف ينتقل مرض السل؟",
        "ما هي أسباب السمنة وزيادة الوزن؟",
        "ما هي مخاطر استهلاك الكحول على الصحة؟",
        "كم ينبغي أن يتناول البالغ من الملح يوميًا؟",
        "ما مقدار النشاط البدني الموصى به للبالغين؟",
        "ما هو أفضل علاج للإنفلونزا؟",
    ],
}

ARABE = re.compile(r"[\u0600-\u06FF]")
MOTS_EN = {"the", "of", "and", "is", "are", "what", "how", "which", "for", "to", "in",
           "with", "does", "do", "can", "should", "why", "who", "when", "a", "an"}
MOTS_FR = {"le", "la", "les", "des", "du", "une", "un", "est", "dans", "pour", "que", "qui",
           "et", "de", "en", "sont", "quels", "quelles", "quel", "quelle", "comment",
           "pourquoi", "combien", "ce", "se"}


def langue_question(q):
    """Devine la langue de la question : ar, en ou fr."""
    if ARABE.search(q):
        return "ar"
    mots = re.findall(r"[a-zàâçéèêëîïôûùüÿœ']+", q.lower())
    en = sum(w in MOTS_EN for w in mots)
    fr = sum(w in MOTS_FR for w in mots)
    return "en" if en > fr else "fr"

# ---------------------------------------------------------------------------
# Chargement des pipelines (une seule fois grâce à cache_resource)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Chargement du pipeline français…")
def charger_fr():
    """Recherche hybride + reranking du pipeline fr, génération avec le même format que ar
    (réponse courte en texte brut, citations (document, p.N) dans le texte)."""
    from ar.src.generate import answer
    from rerank import MODEL_FINETUNED_V2, search_reranked

    # reranker fine-tuné s'il est présent, sinon reranker standard
    modele = "v2" if Path(MODEL_FINETUNED_V2).exists() else "base"

    def rechercher(question, k, langue):
        return search_reranked(
            question, k=k, candidats=30, langue=langue, modele_type=modele
        )

    return rechercher, answer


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

st.session_state.setdefault("messages", {"fr": [], "ar": []})

with st.sidebar:
    st.header("Paramètres")
    mode = st.radio(
        "Pipeline",
        options=list(MODES),
        format_func=lambda m: MODES[m],
    )
    choix_langue = st.selectbox(
        "Langue des documents", ["Auto", "Toutes", "fr", "en", "ar"],
        help="Auto : documents dans la langue de la question (pipeline français) ; "
             "tous les documents pour le pipeline arabe.",
    )
    k = st.slider(
        "Nombre de passages utilisés (k)", 1, 10, 5,
        help="Au-delà de 10, la requête dépasse la limite de tokens par minute de Groq (offre gratuite).",
    )
    if mode == "ar":
        st.caption("Embeddings : multilingual-e5-base fine-tuné (collection docs_ar_e5ft)")
    else:
        st.caption("Embeddings : MiniLM multilingue + cross-encoder (collection docs_fr)")
    if not os.environ.get("LLM_API_KEY"):
        st.info("Pas de clé LLM détectée : le pipeline arabe répond en mode extractif (passages bruts).")
    if st.button("Effacer la conversation"):
        st.session_state.messages[mode] = []
        st.rerun()

L = LIBELLES[mode]
historique = st.session_state.messages[mode]

# ---------------------------------------------------------------------------
# Chargement du pipeline choisi
# ---------------------------------------------------------------------------

try:
    if mode == "fr":
        search_fr, answer_fr = charger_fr()
    else:
        search_ar, answer_ar = charger_ar()
except Exception as e:
    if mode == "fr":
        st.error(
            "Impossible de charger le pipeline français. Vérifie que l'index Qdrant "
            "(fr/data_derived/qdrant_db) existe et que les dépendances sont installées."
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

st.title(L["titre"])
st.caption(L["legende"])


def afficher_texte(texte, rtl):
    if rtl:
        corps = html.escape(texte).replace("\n", "<br>")
        st.markdown(f'<div class="rtl">{corps}</div>', unsafe_allow_html=True)
    else:
        st.markdown(texte)


def afficher_citations(citations, rtl):
    lib = LIBELLES["ar" if rtl else "fr"]
    if not citations:
        st.caption(lib["aucune_source"])
        return
    with st.expander(f"{lib['sources']} ({len(citations)})"):
        for c in citations:
            prefixe = f"[{c['source']}] " if "source" in c else ""
            st.markdown(
                f"{prefixe}`{c['doc_id']}` — {lib['page']} {c['page_ou_section']}"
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
            args=(q,),
            use_container_width=True,
        )

for m in historique:
    with st.chat_message(m["role"]):
        afficher_texte(m["content"], m.get("rtl", False))
        if m["role"] == "assistant":
            afficher_citations(m.get("citations", []), m.get("rtl", False))

# ---------------------------------------------------------------------------
# Nouvelle question (saisie ou question préparée)
# ---------------------------------------------------------------------------

question = st.chat_input(L["placeholder"])
if st.session_state.get("question_preparee"):
    question = st.session_state.pop("question_preparee")

if question:
    rtl = mode == "ar" or bool(ARABE.search(question))
    if choix_langue == "Auto":
        langue = None  # Auto : pas de filtre, le reranker trie (y compris en translingue)
    else:
        langue = None if choix_langue == "Toutes" else choix_langue
    historique.append({"role": "user", "content": question, "rtl": rtl})
    with st.chat_message("user"):
        afficher_texte(question, rtl)

    with st.chat_message("assistant"):
        try:
            with st.spinner(L["spinner"]):
                if mode == "fr":
                    passages = search_fr(question, k, langue)
                    resultat = answer_fr(question, k=k, passages=passages)
                else:
                    passages = search_ar(question, k=k, langue=langue)
                    resultat = answer_ar(question, k=k, passages=passages)
            texte = resultat["reponse"]
            citations = resultat["citations"]
            afficher_texte(texte, rtl)
            afficher_citations(citations, rtl)
            historique.append(
                {"role": "assistant", "content": texte, "citations": citations, "rtl": rtl}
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