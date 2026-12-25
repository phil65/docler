"""Tests for chunk boundary markers in a document's content."""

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
