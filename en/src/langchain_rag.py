"""Version LangChain du pipeline RAG anglais (couche additive).

retrieve.py et generate.py restent inchangés. Ce module réutilise leur logique :
- recherche : `retrieve.search` (dense, découpage page ou section) enveloppée dans un
  `BaseRetriever` LangChain ;
- prompt, contexte numéroté, extraction des citations : éléments de `generate.py` ;
- génération : ChatPromptTemplate | ChatGroq | StrOutputParser (chaîne LCEL).

`answer_lc(query, k, passages=None, llm=None)` a le même contrat que `generate.answer` :
    {"reponse": str, "citations": [{"doc_id", "page_ou_section"}]}

Démo : python -m en.src.langchain_rag "question"
"""

import os
from typing import List, Optional

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from .generate import SYSTEM_PROMPT, _build_context, _extract_citations

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "{instructions}"),
        ("human", "Passages:\n{contexte}\n\nQuestion: {question}"),
    ]
)


def to_documents(passages: List[dict]) -> List[Document]:
    return [
        Document(
            page_content=p["texte"],
            metadata={
                "doc_id": p["doc_id"],
                "page_ou_section": p["page_ou_section"],
                "score": p.get("score"),
                "langue": p.get("langue"),
                "strategie": p.get("strategie"),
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


class EnglishRetriever(BaseRetriever):
    """Retriever LangChain qui appelle en.src.retrieve.search."""

    k: int = 5
    langue: Optional[str] = None  # None = translingue
    strategie: Optional[str] = None  # None = `strategie_generation` de config.yaml

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        from .ingest import load_config
        from .retrieve import search  # import tardif : charge Qdrant et le modèle à l'usage

        strategie = self.strategie or load_config()["strategie_generation"]
        return to_documents(
            search(query, k=self.k, langue=self.langue, strategie=strategie)
        )


def get_llm() -> BaseChatModel:
    """ChatGroq, modèle et clé comme dans generate.py (config.yaml, GROQ_API_KEY)."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY manquante : renseigne-la dans en/.env")

    from langchain_groq import ChatGroq

    from .ingest import load_config

    return ChatGroq(model=load_config()["llm_model"], temperature=0, api_key=key)


def build_chain(retriever: Runnable, llm: BaseChatModel) -> Runnable:
    """Chaîne : question -> {"reponse", "citations"}."""
    generation = PROMPT | llm | StrOutputParser()

    return (
        {"question": RunnablePassthrough(), "docs": retriever}
        | RunnablePassthrough.assign(
            contexte=lambda x: _build_context(to_passages(x["docs"])),
            instructions=lambda _: SYSTEM_PROMPT,
        )
        | RunnablePassthrough.assign(reponse=lambda x: generation.invoke(x).strip())
        | RunnableLambda(
            lambda x: {
                "reponse": x["reponse"],
                "citations": _extract_citations(x["reponse"], to_passages(x["docs"])),
            }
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
        retriever = EnglishRetriever(k=k)

    return build_chain(retriever, llm or get_llm()).invoke(query)


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "What are the risk factors for hypertension?"
    resultat = answer_lc(q)
    print(resultat["reponse"], "\n\nSources:")
    for c in resultat["citations"]:
        print(f"- {c['doc_id']} ({c['page_ou_section']})")
