"""Tests for AIChunker line range validation and gap recovery."""

import logging

import pytest

from docler.chunkers.ai_chunker import AIChunker
from docler.chunkers.ai_chunker.models import Chunk, Chunks
from docler.markdown import Document


def _make_doc(num_lines: int = 10) -> Document:
    return Document(content="\n".join(f"line{i}" for i in range(1, num_lines + 1)))


def _make_chunker(rows: list[tuple[int, int]]) -> AIChunker:
    chunker = AIChunker(model="x")

    async def fake_get_chunks(text: str) -> Chunks:
        return Chunks(
            chunks=[
                Chunk(start_row=start, end_row=end, keywords=[], references=[])
                for start, end in rows
            ]
        )

    chunker._get_chunks = fake_get_chunks  # type: ignore[method-assign]
    return chunker


@pytest.mark.parametrize(
    ("name", "rows"),
    [
        ("gap", [(1, 4), (7, 10)]),
        ("stops_early", [(1, 4)]),
        ("starts_late", [(4, 10)]),
        ("counts_from_0", [(0, 4), (5, 9)]),
        ("past_the_end", [(1, 10), (11, 15)]),
        ("clamped_end", [(1, 5), (6, 15)]),
        ("reversed", [(4, 1), (5, 10)]),
        ("out_of_order", [(6, 10), (1, 5)]),
        ("empty_response", []),
    ],
)
async def test_ai_chunker_preserves_all_lines_without_empty_chunks(
    name: str,
    rows: list[tuple[int, int]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    doc = _make_doc(10)
    chunker = _make_chunker(rows)

    with caplog.at_level(logging.WARNING, logger="docler.chunkers.ai_chunker"):
        chunks = await chunker.split(doc)

    chunk_lines = [c.content.splitlines() for c in chunks]
    all_lines = {line for lines in chunk_lines for line in lines}
    expected_lines = set(doc.content.splitlines())

    assert all_lines == expected_lines, f"{name}: missing {sorted(expected_lines - all_lines)}"
    assert [] not in chunk_lines, f"{name}: produced empty chunk"
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    if name != "out_of_order":
        assert caplog.records, f"{name}: expected warning log"


async def test_ai_chunker_empty_document() -> None:
    doc = Document(content="")
    chunker = _make_chunker([(1, 3)])

    chunks = await chunker.split(doc)

    assert chunks == []


async def test_ai_chunker_valid_ranges_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    doc = _make_doc(10)
    chunker = _make_chunker([(1, 4), (5, 10)])

    with caplog.at_level(logging.WARNING, logger="docler.chunkers.ai_chunker"):
        chunks = await chunker.split(doc)

    assert [c.content.splitlines() for c in chunks] == [
        ["line1", "line2", "line3", "line4"],
        ["line5", "line6", "line7", "line8", "line9", "line10"],
    ]
    assert not caplog.records
