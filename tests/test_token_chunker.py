"""Tests for the token-aware chunker (with a word count as the tokenizer) and its counting."""

import itertools

import pytest
import tiktoken

from docler.chunkers.token_chunker import TokenAwareChunker, chunker as token_chunker_module
from docler.chunkers.token_chunker.chunker import count_tokens
from docler.markdown import Document


@pytest.fixture(autouse=True)
def word_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(token_chunker_module, "count_tokens", lambda text, _: len(text.split()))


def _doc(lines: list[str]) -> Document:
    return Document(content="\n".join(lines), source_path="x.md")


def _spans(chunks) -> list[tuple[int, int]]:
    return [(c.metadata["start_line"], c.metadata["end_line"]) for c in chunks]


async def test_document_that_fits_is_one_chunk():
    # The overlap step used to add a second chunk of lines 11-30 the first one already had.
    lines = [f"line {i}" for i in range(30)]
    chunker = TokenAwareChunker(model="gpt-4", max_tokens_per_chunk=1000)
    assert _spans(await chunker.split(_doc(lines))) == [(1, 30)]


async def test_chunks_stay_within_the_token_limit():
    # Each chunk used to take at least 100 lines, whatever their token count.
    lines = [f"line {i} " + "word " * 18 for i in range(100)]  # 20 tokens per line
    chunker = TokenAwareChunker(model="gpt-4", max_tokens_per_chunk=200, chunk_overlap_lines=2)
    chunks = await chunker.split(_doc(lines))
    assert all(c.metadata["token_count"] <= 200 for c in chunks)  # noqa: PLR2004
    spans = _spans(chunks)
    assert spans[0] == (1, 10)
    assert spans[-1][1] == 100  # noqa: PLR2004
    # Each chunk starts within (or right after) the previous one: no line is skipped.
    for (_, prev_end), (start, _) in itertools.pairwise(spans):
        assert start <= prev_end + 1


async def test_overlap_larger_than_a_chunk_skips_no_lines():
    lines = [f"line {i} " + "word " * 18 for i in range(60)]
    chunker = TokenAwareChunker(model="gpt-4", max_tokens_per_chunk=200, chunk_overlap_lines=30)
    spans = _spans(await chunker.split(_doc(lines)))
    covered = {line for start, end in spans for line in range(start, end + 1)}
    assert covered == set(range(1, 61))
    assert len(spans) < 60  # noqa: PLR2004


def test_tokens_are_counted_for_the_model_in_a_full_identifier():
    text = "Tokens of näive, unusual wörds 🎉"
    expected = len(tiktoken.encoding_for_model("gpt-4o").encode(text))
    for name in ("gpt-4o", "openai:gpt-4o", "openrouter/openai/gpt-4o"):
        assert count_tokens(text, name) == expected


def test_tokens_of_a_model_tiktoken_does_not_know_are_estimated():
    text = "Hello world"
    assert count_tokens(text, "anthropic:claude-opus-5-5") == count_tokens(text, "gpt-4") > 0


def test_a_special_token_in_the_text_is_counted_as_text():
    # tiktoken raises for these by default, which failed the whole document.
    text = "before <|endoftext|> after"
    assert count_tokens(text, "gpt-4") > count_tokens("before  after", "gpt-4")
