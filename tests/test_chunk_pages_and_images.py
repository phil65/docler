"""Page numbers and images of chunks, for all chunkers."""

import re
import time
from typing import TYPE_CHECKING

import pytest

from docler.chunkers.ai_chunker.models import Chunk
from docler.chunkers.ai_chunker.utils import create_text_chunk
from docler.chunkers.llamaindex_chunker import LlamaIndexChunker
from docler.chunkers.markdown_chunker import MarkdownChunker
from docler.chunkers.token_chunker import TokenAwareChunker, chunker as token_chunker_module
from docler.markdown import Document, Image, create_page_break
from docler.markdown.utils import get_line_pages


if TYPE_CHECKING:
    from docler.chunkers.base import TextChunker


@pytest.fixture(autouse=True)
def _word_tokens(monkeypatch: pytest.MonkeyPatch):
    """Count words: tiktoken would download its vocabulary."""
    monkeypatch.setattr(token_chunker_module, "count_tokens", lambda text, _: len(text.split()))


def _pages(*texts: str, first: int = 1) -> str:
    return "\n\n".join(f"{create_page_break(i)}\n\n{t}" for i, t in enumerate(texts, start=first))


def _image(filename: str) -> Image:
    return Image(id=filename, content=b"x", mime_type="image/png", filename=filename)


@pytest.fixture(params=["markdown", "token", "llamaindex"])
def chunker(request: pytest.FixtureRequest) -> TextChunker:
    match request.param:
        case "markdown":
            return MarkdownChunker()
        case "token":
            return TokenAwareChunker(model="gpt-4")
        case _:
            pytest.importorskip("llama_index.core")
            return LlamaIndexChunker()


async def test_chunks_have_the_page_they_start_on(chunker: TextChunker):
    doc = Document(content=_pages("# One\n\nw1", "# Two\n\nw2", "more\n\n# Three\n\nw3", first=4))
    chunks = await chunker.split(doc)
    for word, page in (("w1", 4), ("w2", 5), ("w3", 6)):
        found = next(c for c in chunks if word in c.content)
        # One chunk for everything starts on the first page.
        assert found.page_number == (page if len(chunks) > 1 else 4)
    assert [c.page_number for c in await chunker.split(Document(content="# One"))] == [None]


async def test_images_with_similar_names(chunker: TextChunker):
    images = [_image("1.png"), _image("11.png")]
    doc = Document(content="![a](11.png) and again ![a](11.png)", images=images)
    chunks = await chunker.split(doc)
    assert [image.filename for image in chunks[0].images] == ["11.png"]


async def test_split_sections_have_the_page_of_each_part():
    words = [" ".join([f"p{i}"] * 200) for i in range(1, 5)]  # 599 characters each
    doc = Document(content=_pages(f"# Long\n\n{words[0]}", *words[1:]))
    chunks = await MarkdownChunker(max_chunk_size=500, chunk_overlap=0).split(doc)

    assert {chunk.page_number for chunk in chunks} == {1, 2, 3, 4}
    for chunk in chunks[1:]:  # the first one is only the page break before the heading
        first_word = next(w for w in chunk.content.split() if re.fullmatch(r"p\d", w))
        assert first_word == f"p{chunk.page_number}"


async def test_token_chunks_in_the_middle_of_a_page():
    doc = Document(content=_pages(*("\n".join([f"p{i}"] * 100) for i in range(1, 4))))
    chunker = TokenAwareChunker(model="gpt-4", max_tokens_per_chunk=100, chunk_overlap_lines=3)
    chunks = await chunker.split(doc)
    assert {chunk.page_number for chunk in chunks} == {1, 2, 3}
    for chunk in chunks:
        first = next(line for line in chunk.content.splitlines() if line.startswith("p"))
        assert first == f"p{chunk.page_number}"


def test_ai_chunks_have_pages_and_images():
    content = _pages("one", "![a](11.png)")
    doc = Document(content=content, images=[_image("1.png"), _image("11.png")])
    rows = len(content.splitlines())
    chunk = Chunk(start_row=4, end_row=rows, keywords=[], references=[])
    result = create_text_chunk(doc, chunk, 0)
    assert result.page_number == 2  # noqa: PLR2004
    assert [image.filename for image in result.images] == ["11.png"]
    outside = Chunk(start_row=rows + 5, end_row=rows + 9, keywords=[], references=[])
    assert create_text_chunk(doc, outside, 0).page_number is None


def test_unfinished_page_breaks_take_no_time():
    line = '<!-- docler:page_break "next_page": ' * 20_000
    start = time.perf_counter()
    assert get_line_pages(line) == [None]
    assert time.perf_counter() - start < 5  # noqa: PLR2004
