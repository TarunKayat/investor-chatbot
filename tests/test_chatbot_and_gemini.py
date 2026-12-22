import pytest
from google.genai import errors

import config
import gemini_client
from chatbot import NO_ANSWER, answer_question, build_prompt, format_sources
from conftest import fake_embed
from embed_store import build_index
from gemini_client import LLMError, generate

CHUNKS = [
    {"text": "Revenue was 4,39,695 crore in FY25.", "source": "report.pdf", "page": 12, "language": "en"},
    {"text": "The dividend was 6 rupees per share.", "source": "report.pdf", "page": 40, "language": "en"},
]


@pytest.fixture
def index():
    return build_index(CHUNKS, embed_fn=fake_embed)


def test_prompt_has_numbered_sources_and_language():
    prompt = build_prompt("売上高は？", CHUNKS, "ja")
    assert "[1] (report.pdf, page 12)" in prompt and "[2] (report.pdf, page 40)" in prompt
    assert "Answer in Japanese" in prompt
    assert "Answer in English" in build_prompt("Revenue?", CHUNKS, "en")


def test_answer_uses_generate(index):
    seen = {}

    def fake_generate(prompt):
        seen["prompt"] = prompt
        return "Revenue was 4,39,695 crore [1]."

    answer, sources = answer_question("What was revenue?", index, CHUNKS, generate_fn=fake_generate, embed_fn=fake_embed)
    assert answer.startswith("Revenue was")
    assert sources and "Revenue was 4,39,695" in seen["prompt"]


def test_answer_survives_llm_errors(index):
    def failing(prompt):
        raise LLMError("quota reached")

    answer, sources = answer_question("What was revenue?", index, CHUNKS, generate_fn=failing, embed_fn=fake_embed)
    assert "quota reached" in answer and sources == []


def test_no_hits_gives_no_answer_message(index):
    answer, _ = answer_question("   ", index, CHUNKS, generate_fn=lambda p: "unused", embed_fn=fake_embed)
    assert answer == NO_ANSWER["en"]


def test_format_sources_removes_duplicates():
    hits = CHUNKS + [CHUNKS[0]]
    assert format_sources(hits) == "report.pdf p.12, report.pdf p.40"


# ------------------------------------------------------------- gemini --
class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.models = self

    def generate_content(self, model, contents):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return FakeResponse(outcome)


def api_error(cls, code, message):
    return cls(code, {"error": {"code": code, "message": message, "status": "X"}})


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(gemini_client.time, "sleep", lambda s: None)


def test_retries_temporary_errors():
    client = FakeClient([api_error(errors.ServerError, 503, "overloaded"), "answer"])
    assert generate("q", client=client) == "answer"
    assert client.calls == 2


def test_gives_up_after_retries():
    client = FakeClient([api_error(errors.ServerError, 503, "overloaded")] * 3)
    with pytest.raises(LLMError, match="503"):
        generate("q", client=client)
    assert client.calls == 3


def test_invalid_key_message():
    client = FakeClient([api_error(errors.ClientError, 400, "API key not valid. Please pass a valid API key.")])
    with pytest.raises(LLMError, match="key is not valid"):
        generate("q", client=client)


def test_blocked_or_empty_answer():
    with pytest.raises(LLMError, match="no answer"):
        generate("q", client=FakeClient([None]))


def test_network_errors_are_retried_then_reported():
    client = FakeClient([ConnectionError("offline")] * 3)
    with pytest.raises(LLMError, match="Could not reach Gemini"):
        generate("q", client=client)


def test_missing_api_key(monkeypatch):
    monkeypatch.setattr(config, "gemini_api_key", lambda: None)
    gemini_client.get_client.cache_clear()
    with pytest.raises(LLMError, match="No Gemini API key"):
        gemini_client.get_client()
    gemini_client.get_client.cache_clear()


# ------------------------------------------------- japanese questions --
def test_japanese_question_is_also_searched_in_english(index):
    prompts = []

    def fake_generate(prompt):
        prompts.append(prompt)
        if prompt.startswith("Translate"):
            return "What was the dividend per share?"
        return "配当は1株当たり6ルピーでした [1]。"

    answer, sources = answer_question("1株当たりの配当はいくらですか？", index, CHUNKS, generate_fn=fake_generate, embed_fn=fake_embed)
    assert prompts[0].startswith("Translate")
    assert sources[0]["page"] == 40  # found through the English translation
    assert "Answer in Japanese" in prompts[1]
    assert answer.startswith("配当")


def test_translation_failure_falls_back_to_original(index):
    def fake_generate(prompt):
        if prompt.startswith("Translate"):
            raise LLMError("quota")
        return "答え"

    answer, _ = answer_question("配当 dividend", index, CHUNKS, generate_fn=fake_generate, embed_fn=fake_embed)
    assert answer == "答え"


def test_english_question_is_not_translated(index):
    prompts = []
    answer_question("What was revenue?", index, CHUNKS, generate_fn=lambda p: prompts.append(p) or "ok", embed_fn=fake_embed)
    assert len(prompts) == 1 and not prompts[0].startswith("Translate")
