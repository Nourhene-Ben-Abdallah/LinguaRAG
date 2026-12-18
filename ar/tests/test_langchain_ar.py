"""Tests de la couche LangChain (ar) : sans Qdrant, sans modèle, sans clé API."""

from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from ar.src import generate
from ar.src.langchain_rag import answer_lc

PASSAGES = [
    {"doc_id": "diabete_ar", "page_ou_section": 3, "texte": "نص أول", "score": 0.9},
    {"doc_id": "sel_ar", "page_ou_section": 7, "texte": "نص ثان", "score": 0.8},
]
REPONSE = "Le diabete touche 10 % des adultes [1] et le sel est a limiter [2]."


class FauxGroq:
    """Imite groq.Groq : chat.completions.create(...) -> .choices[0].message.content"""

    def __init__(self, texte):
        msg = SimpleNamespace(content=texte)
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=msg)])
            )
        )


def test_meme_sortie_que_generate_answer(monkeypatch):
    monkeypatch.setattr(generate, "load_config", lambda: {"llm_model": "x"})
    attendu = generate.answer("q", passages=PASSAGES, llm=FauxGroq(REPONSE))
    obtenu = answer_lc(
        "q", passages=PASSAGES, llm=FakeListChatModel(responses=[REPONSE])
    )
    assert obtenu == attendu


def test_aucun_passage():
    res = answer_lc("q", passages=[], llm=FakeListChatModel(responses=["inutile"]))
    assert res == {"reponse": "Aucun passage trouve dans les documents.", "citations": []}


def test_repli_extractif_sans_cle(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert answer_lc("q", passages=PASSAGES) == generate._extractive(PASSAGES)
