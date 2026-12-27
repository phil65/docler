"""Tests for chunk boundary markers in a document's content."""

from datetime import UTC, datetime

import pytest

from docler.chunkers.llamaindex_chunker import LlamaIndexChunker
from docler.chunkers.markdown_chunker import MarkdownChunker
from docler.markdown import Document, TextChunk, split_markdown_by_chunks


CONTENT = "\n".join(f"line {i}" for i in range(1, 9))


def _chunk(index: int, start: int, end: int, **metadata: object) -> TextChunk:
    lines = CONTENT.splitlines()[start - 1 : end]
    meta = {"start_line": start, "end_line": end, **metadata}
    return TextChunk(content="\n".join(lines), source_doc_id="x", chunk_index=index, metadata=meta)


def test_boundaries_keep_every_line():
    # The first chunk's lines were dropped when there was more than one chunk.
    doc = Document(content=CONTENT, source_path="x")
    marked = MarkdownChunker().add_chunk_boundaries_to_doc(doc, [_chunk(0, 1, 4), _chunk(1, 5, 8)])
    pieces = split_markdown_by_chunks(marked.content)
    assert [(meta["chunk_id"], text) for meta, text in pieces] == [
        (0, "line 1\nline 2\nline 3\nline 4"),
        (1, "line 5\nline 6\nline 7\nline 8"),
    ]


def test_overlapping_chunks_get_a_boundary_at_their_start():
    doc = Document(content=CONTENT, source_path="x")
    chunks = [_chunk(0, 1, 5), _chunk(1, 4, 8)]
    marked = MarkdownChunker().add_chunk_boundaries_to_doc(doc, chunks)
    texts = [text for _, text in split_markdown_by_chunks(marked.content)]
    assert texts == ["line 1\nline 2\nline 3", "line 4\nline 5\nline 6\nline 7\nline 8"]


def test_metadata_that_is_not_json_is_left_out():
    # LlamaIndexChunker puts node relationships (objects) into the chunk metadata.
    doc = Document(content=CONTENT, source_path="x")
    chunk = _chunk(0, 1, 8, relationships=object(), header="Intro")
    marked = MarkdownChunker().add_chunk_boundaries_to_doc(doc, [chunk])
    [(meta, text)] = split_markdown_by_chunks(marked.content)
    assert meta == {"chunk_id": 0, "header": "Intro"}
    assert text == CONTENT


async def test_chunk_boundary_escapes_html_comment_close():
    from docler.markdown.utils import get_chunk_boundaries

    doc = Document(content="# Flow A --> B\ntext")
    marked = await MarkdownChunker().chunk_with_boundaries(doc)
    boundaries = list(get_chunk_boundaries(marked.content))
    assert boundaries == [{"chunk_id": 0, "header": "Flow A --> B", "level": 1}]
    [(meta, text)] = split_markdown_by_chunks(marked.content)
    assert meta["header"] == "Flow A --> B"
    assert "text" in text


async def test_markdown_chunk_with_boundaries_marks_all_sections_and_keeps_metadata():
    created = datetime(2026, 1, 2, 3, 4, tzinfo=UTC)
    modified = datetime(2026, 2, 3, 4, 5, tzinfo=UTC)
    doc = Document(
        content="# One\nbody 1\n# Two\nbody 2\n# Three\nbody 3",
        author="Alice",
        created=created,
        modified=modified,
    )
    chunker = MarkdownChunker()
    chunks = await chunker.split(doc)
    marked = await chunker.chunk_with_boundaries(doc)
    pieces = split_markdown_by_chunks(marked.content)
    assert len(chunks) == 3  # noqa: PLR2004
    assert [(meta["chunk_id"], text) for meta, text in pieces] == [
        (0, "# One\nbody 1"),
        (1, "# Two\nbody 2"),
        (2, "# Three\nbody 3"),
    ]
    assert marked.author == "Alice"
    assert marked.created == created
    assert marked.modified == modified


async def test_markdown_chunk_with_boundaries_marks_fallback_splits():
    content = "\n".join(f"line {i:02d}" for i in range(1, 13))
    doc = Document(content=content, source_path="x.md")
    chunker = MarkdownChunker(max_chunk_size=32, chunk_overlap=0)
    chunks = await chunker.split(doc)
    marked = await chunker.chunk_with_boundaries(doc)
    pieces = split_markdown_by_chunks(marked.content)
    assert len(pieces) == len(chunks) > 1
    assert "\n".join(text for _, text in pieces) == content


async def test_llamaindex_chunk_with_boundaries_marks_all_sections():
    pytest.importorskip("llama_index.core")
    doc = Document(content="# One\nbody 1\n# Two\nbody 2\n# Three\nbody 3", author="Alice")
    marked = await LlamaIndexChunker().chunk_with_boundaries(doc)
    pieces = split_markdown_by_chunks(marked.content)
    assert len(pieces) == 3  # noqa: PLR2004
    assert [text for _, text in pieces] == ["# One\nbody 1", "# Two\nbody 2", "# Three\nbody 3"]
    assert marked.author == "Alice"
