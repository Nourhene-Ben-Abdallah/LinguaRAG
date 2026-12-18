"""Version LangChain du pipeline RAG arabe (couche additive).

retrieve.py et generate.py restent inchangés. Ce module réutilise leur logique :
- recherche : `retrieve.search` (dense, fusion RRF, reranker optionnel) enveloppée dans un
  `BaseRetriever` LangChain ;
- prompt, contexte, étiquetage des citations : fonctions de `generate.py` ;
- génération : ChatPromptTemplate | ChatGroq | StrOutputParser (chaîne LCEL).

`answer_lc(query, k, passages=None, llm=None)` a le même contrat que `generate.answer` :
    {"reponse": str, "citations": [{"doc_id", "page_ou_section"}]}
Sans clé LLM_API_KEY, repli extractif comme dans generate.py.

Démo : python -m ar.src.langchain_rag "question"
"""

import os
from typing import List, Optional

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

from .generate import (
    SYSTEM_PROMPT,
    _citations,
    _context,
    _etiqueter,
    _extractive,
    _numeros_cites,
)

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "{instructions}"),
        ("human", "Question : {question}\n\nPassages :\n{contexte}"),
    ]
)


# --------------------------------------------------
# Conversions Document <-> passage (format des fonctions de generate.py)
# --------------------------------------------------


def to_documents(passages: List[dict]) -> List[Document]:
    return [
        Document(
            page_content=p["texte"],
            metadata={
                "doc_id": p["doc_id"],
                "page_ou_section": p["page_ou_section"],
                "score": p.get("score"),
            },
        )
        for p in passages
    ]


def to_passages(docs: List[Document]) -> List[dict]:
    return [
        {
            "doc_id": d.metadata["doc_id"],
            "page_ou_section": d.metadata["page_ou_section"],
            "score": d.metadata.get("score"),
            "texte": d.page_content,
        }
        for d in docs
    ]


# --------------------------------------------------
# Retriever
# --------------------------------------------------


class ArabicRetriever(BaseRetriever):
    """Retriever LangChain qui appelle ar.src.retrieve.search."""

    k: int = 5
    langue: Optional[str] = None  # filtre sur la langue du document ; None = translingue

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        from .retrieve import search  # import tardif : charge modèle et Qdrant à l'usage

        return to_documents(search(query, k=self.k, langue=self.langue))


# --------------------------------------------------
# LLM et chaîne
# --------------------------------------------------


def get_llm() -> Optional[BaseChatModel]:
    """ChatGroq si LLM_API_KEY est définie, sinon None (mode extractif)."""
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        return None

    from langchain_groq import ChatGroq

    from .index import load_config

    return ChatGroq(
        model=load_config().get("llm_model", "openai/gpt-oss-120b"),
        temperature=0.2,
        max_tokens=800,
        api_key=api_key,
    )


def build_chain(retriever: Runnable, llm: Optional[BaseChatModel]) -> Runnable:
    """Chaîne : question -> {"reponse", "citations"}."""
    generation = PROMPT | llm | StrOutputParser() if llm is not None else None

    def _repondre(x: dict) -> dict:
        passages = to_passages(x["docs"])
        texte = generation.invoke(x).strip()
        utilises = _numeros_cites(texte, len(passages))
        texte = _etiqueter(texte, passages)
        cites = [passages[i - 1] for i in utilises] or passages  # sans marqueur : tous
        return {"reponse": texte, "citations": _citations(cites)}

    return (
        {"question": RunnablePassthrough(), "docs": retriever}
        | RunnablePassthrough.assign(
            contexte=lambda x: _context(to_passages(x["docs"])),
            instructions=lambda _: SYSTEM_PROMPT,
        )
        | RunnableBranch(
            (
                lambda x: not x["docs"],
                RunnableLambda(
                    lambda _: {
                        "reponse": "Aucun passage trouve dans les documents.",
                        "citations": [],
                    }
                ),
            ),
            (
                lambda _: generation is None,
                RunnableLambda(lambda x: _extractive(to_passages(x["docs"]))),
            ),
            RunnableLambda(_repondre),
        )
    )


def answer_lc(
    query: str,
    k: int = 5,
    *,
    passages: Optional[List[dict]] = None,
    llm: Optional[BaseChatModel] = None,
) -> dict:
    """Équivalent LangChain de generate.answer (mêmes paramètres, même sortie).

    `passages` : passages déjà recherchés (court-circuite le retriever).
    `llm` : modèle LangChain à utiliser à la place de ChatGroq.
    """
    if passages is not None:
        retriever: Runnable = RunnableLambda(lambda _: to_documents(passages))
    else:
        retriever = ArabicRetriever(k=k)

    return build_chain(retriever, llm or get_llm()).invoke(query)


if __name__ == "__main__":
    import sys

    resultat = answer_lc(sys.argv[1])
    print(resultat["reponse"])
    print("\nSources :")
    for c in resultat["citations"]:
        print(f"  - {c['doc_id']}, page {c['page_ou_section']}")
