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
