"""Version LangChain du pipeline RAG français (couche additive).

Ce module N'EST PAS un remplacement : retrieve.py, rerank.py et generate.py restent
inchangés et continuent de fonctionner. LangChain est branché par-dessus :

    question
      |-- HybridRerankRetriever  (BaseRetriever : BM25 + dense Qdrant + RRF + cross-encoder,
      |                           via rerank.search_reranked -> List[Document])
      |-- format_docs            (construit les blocs "[Source i] Document : ..., page : ...")
      |-- ChatPromptTemplate | ChatGroq | StrOutputParser   (génération, chaîne LCEL)
      `-- extraction des citations [Source n]

`answer_lc(query, k, langue)` a exactement le même contrat que `generate.answer` :
    {"reponse": str, "citations": [{"source", "doc_id", "page_ou_section"}]}

Lancement rapide :
    python fr/src/langchain_rag.py
"""

import os
import re
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import (
    Runnable,
    RunnableBranch,
    RunnableLambda,
    RunnablePassthrough,
)

# Même fichier .env que generate.py (GROQ_API_KEY, QDRANT_URL, ...)
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

MODELE_LLM = os.getenv("FR_LLM_MODEL", "openai/gpt-oss-20b")
MESSAGE_AUCUN_RESULTAT = "Aucune information pertinente trouvée."

# Identiques à generate.py : on ne change pas le comportement du modèle.
INSTRUCTIONS = (
    "Tu es un assistant documentaire spécialisé en santé publique. "
    "Réponds en français uniquement à partir des passages fournis. "
    "N'invente aucune information. "
    "Si les passages ne permettent pas de répondre, indique-le clairement. "
    "Cite chaque information importante avec son numéro de source, "
    "par exemple [Source 1] ou [Source 2]. "
    "Utilise uniquement les numéros des sources fournies. "
    "Ne donne pas de conseil médical personnalisé."
)

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "{instructions}"),
        ("human", "Question : {question}\n\nPassages documentaires :\n{contexte}"),
    ]
)


# --------------------------------------------------
# 1. RETRIEVER LANGCHAIN (enveloppe du pipeline existant)
# --------------------------------------------------


class HybridRerankRetriever(BaseRetriever):
    """Retriever LangChain qui réutilise la recherche hybride + reranking existante."""

    k: int = 5
    candidats: int = 30
    langue: Optional[str] = None
    modele_type: Optional[str] = None  # None = "v2" si le modèle existe, sinon "base"

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        # Import tardif : charge SentenceTransformer / Qdrant seulement à l'usage.
        from rerank import MODEL_FINETUNED_V2, search_reranked

        modele = self.modele_type or (
            "v2" if Path(MODEL_FINETUNED_V2).exists() else "base"
        )
        passages = search_reranked(
            query=query,
            k=self.k,
            candidats=self.candidats,
            langue=self.langue,
            modele_type=modele,
        )
        return [
            Document(
                page_content=p["texte"],
                metadata={
                    "doc_id": p["doc_id"],
                    "page_ou_section": p["page_ou_section"],
                    "langue": p.get("langue"),
                    "version": p.get("version"),
                    "score": p.get("score"),
                    "score_rerank": p.get("score_rerank"),
                },
            )
            for p in passages
        ]


# --------------------------------------------------
# 2. CHAÎNE LCEL
# --------------------------------------------------


def format_docs(docs: List[Document]) -> str:
    """Contexte numéroté, identique à celui de generate.py."""
    return "\n\n".join(
        f"[Source {i}] "
        f"Document : {d.metadata['doc_id']}, "
        f"page : {d.metadata['page_ou_section']}\n"
        f"{d.page_content}"
        for i, d in enumerate(docs, start=1)
    )


def get_llm() -> BaseChatModel:
    """LLM Groq via LangChain (nécessite `pip install langchain-groq`)."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Clé GROQ_API_KEY introuvable dans fr/.env")

    from langchain_groq import ChatGroq

    return ChatGroq(model=MODELE_LLM, temperature=0, api_key=api_key)


def build_chain(retriever: BaseRetriever, llm: BaseChatModel) -> Runnable:
    """Chaîne : question -> {question, docs, contexte, reponse}."""
    generation = PROMPT | llm | StrOutputParser()

    return (
        {"question": RunnablePassthrough(), "docs": retriever}
        | RunnablePassthrough.assign(
            contexte=lambda x: format_docs(x["docs"]),
            instructions=lambda _: INSTRUCTIONS,
        )
        | RunnablePassthrough.assign(
            reponse=RunnableBranch(
                # Aucun passage : on ne sollicite pas le LLM (comme generate.py).
                (lambda x: not x["docs"], RunnableLambda(lambda _: MESSAGE_AUCUN_RESULTAT)),
                generation,
            )
        )
    )


# --------------------------------------------------
# 3. POINT D'ENTRÉE COMPATIBLE AVEC generate.answer
# --------------------------------------------------


def extraire_citations(reponse: str, docs: List[Document]) -> List[dict]:
    """Garde uniquement les sources citées sous la forme [Source n]."""
    texte = reponse.replace("\u202f", " ").replace("\xa0", " ")
    numeros = {
        int(n) for n in re.findall(r"\[Source\s*(\d+)\]", texte, flags=re.IGNORECASE)
    }
    return [
        {
            "source": i,
            "doc_id": d.metadata["doc_id"],
            "page_ou_section": d.metadata["page_ou_section"],
        }
        for i, d in enumerate(docs, start=1)
        if i in numeros
    ]


def answer_lc(
    query: str,
    k: int = 5,
    langue: Optional[str] = None,
    *,
    retriever: Optional[BaseRetriever] = None,
    llm: Optional[BaseChatModel] = None,
) -> dict:
    """Équivalent LangChain de generate.answer (mêmes paramètres, même sortie).

    `retriever` et `llm` sont injectables (tests, autre modèle, autre base).
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("La question ne peut pas être vide.")
    if not isinstance(k, int) or not 1 <= k <= 30:
        raise ValueError("k doit être compris entre 1 et 30.")
    if langue is not None and langue not in ("fr", "en", "ar"):
        raise ValueError("La langue doit être 'fr', 'en', 'ar' ou None.")

    retriever = retriever or HybridRerankRetriever(k=k, langue=langue)
    # Le LLM n'est créé (et la clé exigée) que si des passages existent.
    chain = build_chain(
        retriever, llm or RunnableLambda(lambda pv: get_llm().invoke(pv))
    )

    sortie = chain.invoke(query)
    return {
        "reponse": sortie["reponse"],
        "citations": extraire_citations(sortie["reponse"], sortie["docs"]),
    }


if __name__ == "__main__":
    question = "Quels sont les symptômes du diabète ?"
    resultat = answer_lc(question, k=5, langue="fr")

    print("\nQuestion :", question)
    print("\nRéponse :", resultat["reponse"])
    print("\nCitations :")
    if not resultat["citations"]:
        print("Aucune source citée dans la réponse.")
    for c in resultat["citations"]:
        print(f"Source {c['source']} : {c['doc_id']}, page {c['page_ou_section']}")
