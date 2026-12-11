"""Tests for the token-aware chunker, with a word count as the tokenizer."""

import itertools

import pytest

from docler.chunkers.token_chunker import TokenAwareChunker, chunker as token_chunker_module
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
