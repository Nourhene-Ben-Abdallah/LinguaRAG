"""Tests de la couche LangChain, sans Qdrant, sans modèle, sans clé Groq."""

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever

import langchain_rag as lc


class FakeRetriever(BaseRetriever):
    docs: list = []

    def _get_relevant_documents(self, query, *, run_manager):
        return self.docs


def _doc(doc_id, page, texte):
    return Document(
        page_content=texte, metadata={"doc_id": doc_id, "page_ou_section": page}
    )


def test_citations_et_format_identique_a_generate():
    docs = [_doc("diabete_fr", "3", "Soif intense."), _doc("sel_fr", "7", "Moins de sel.")]
    llm = FakeListChatModel(responses=["La soif est un symptôme [Source\u202f1]."])
    res = lc.answer_lc("Symptômes du diabète ?", retriever=FakeRetriever(docs=docs), llm=llm)
    assert set(res) == {"reponse", "citations"}
    assert res["citations"] == [{"source": 1, "doc_id": "diabete_fr", "page_ou_section": "3"}]


def test_aucun_passage_n_appelle_pas_le_llm():
    llm = FakeListChatModel(responses=["ne doit pas être utilisé"])
    res = lc.answer_lc("Question ?", retriever=FakeRetriever(docs=[]), llm=llm)
    assert res == {"reponse": lc.MESSAGE_AUCUN_RESULTAT, "citations": []}


def test_validations():
    with pytest.raises(ValueError):
        lc.answer_lc("   ")
    with pytest.raises(ValueError):
        lc.answer_lc("ok", k=0)
    with pytest.raises(ValueError):
        lc.answer_lc("ok", langue="de")


def test_retriever_enveloppe_search_reranked(monkeypatch):
    faux = types.ModuleType("rerank")
    faux.MODEL_FINETUNED_V2 = "/chemin/inexistant"
    faux.search_reranked = lambda **kw: [
        {"texte": "t", "doc_id": "d", "page_ou_section": "1", "langue": "fr",
         "version": "v1", "score": 0.1, "score_rerank": 2.0}
    ]
    monkeypatch.setitem(sys.modules, "rerank", faux)
    docs = lc.HybridRerankRetriever(k=3, langue="fr").invoke("q")
    assert docs[0].page_content == "t"
    assert docs[0].metadata["doc_id"] == "d"
