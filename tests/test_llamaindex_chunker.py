"""Tests for the LlamaIndex chunker with the real library."""

import pytest

from docler.chunkers.llamaindex_chunker import LlamaIndexChunker
from docler.markdown import Document


async def test_fixed_llamaindex_chunks_have_the_chunk_size():
    pytest.importorskip("llama_index.core")
    text = "".join(f"This is sentence number {i}. " for i in range(800))
    chunker = LlamaIndexChunker(chunker_type="fixed", chunk_size=500, chunk_overlap=50)
    chunks = await chunker.split(Document(content=text))
    # About 6 tokens per sentence. It was a chunk for each, with all others in the metadata.
    assert 5 < len(chunks) < 30  # noqa: PLR2004
    assert "window" not in chunks[0].metadata


@pytest.mark.parametrize("chunker_type", ["markdown", "token", "fixed", "sentence"])
async def test_an_empty_document_is_no_error(chunker_type):
    pytest.importorskip("llama_index.core")
    chunks = await LlamaIndexChunker(chunker_type=chunker_type).split(Document(content=""))
    assert all(chunk.page_number is None for chunk in chunks)


async def test_markdown_llamaindex_chunks_respect_chunk_size():
    pytest.importorskip("llama_index.core")
    text = "# Title\n\n" + "A sentence of seven words is here. " * 700
    chunker = LlamaIndexChunker(chunker_type="markdown", chunk_size=300, chunk_overlap=20)
    chunks = await chunker.split(Document(content=text))
    assert len(chunks) > 5  # noqa: PLR2004
    assert max(len(c.content) for c in chunks) < 2500  # noqa: PLR2004
    assert all(isinstance(c.metadata.get("start_line"), int) for c in chunks)
