"""Tests de la couche LangChain (en) : sans Qdrant, sans modèle, sans clé API."""

from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from en.src import generate
from en.src.langchain_rag import answer_lc

PASSAGES = [
    {"doc_id": "hta_en", "page_ou_section": "2", "texte": "Salt raises blood pressure."},
    {"doc_id": "obesity_en", "page_ou_section": "5", "texte": "Obesity is a risk factor."},
]
REPONSE = "Salt raises blood pressure [1] and obesity is a risk [2][2]."


class FauxGroq:
    def __init__(self, texte):
        msg = SimpleNamespace(content=texte)
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=msg)])
            )
        )


def test_meme_sortie_que_generate_answer(monkeypatch):
    monkeypatch.setattr(generate, "load_config", lambda: {"llm_model": "x", "strategie_generation": "section"})
    monkeypatch.setattr(generate, "search", lambda *a, **kw: PASSAGES)
    attendu = generate.answer("q", client=FauxGroq(REPONSE))
    obtenu = answer_lc("q", passages=PASSAGES, llm=FakeListChatModel(responses=[REPONSE]))
    assert obtenu == attendu
    assert [c["doc_id"] for c in obtenu["citations"]] == ["hta_en", "obesity_en"]


def test_numero_invente_ignore():
    res = answer_lc("q", passages=PASSAGES, llm=FakeListChatModel(responses=["Answer [9]."]))
    assert res["citations"] == []
