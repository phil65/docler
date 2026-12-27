"""Tests for LLMProofReader with a fake LLM."""

import asyncio
import re
import sys
import types
from typing import Any

import pytest

from docler.markdown import Document, TextChunk
from docler.processors.ai_processor import LineCorrection, LLMProofReader, chunk_line_spans
from docler_config.chunker_configs import MarkdownChunkerConfig
from docler_config.processor_configs import LLMProofReaderConfig


class FakeTalk:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    async def extract_multiple(self, text: str, **_: Any) -> list[LineCorrection]:
        """Correct every numbered line to its upper-case version."""
        self.calls.append(text)
        return [
            LineCorrection(line_number=int(m[1]), corrected=m[2].upper())
            for m in re.finditer(r"^\s*(\d+) \| (.*)$", text, re.MULTILINE)
        ]


@pytest.fixture
def llm_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    class FakeAgent:
        def __init__(self, **_: Any) -> None:
            self.talk = FakeTalk(calls)

        def __class_getitem__(cls, _: Any) -> type[FakeAgent]:
            return cls

    monkeypatch.setitem(sys.modules, "agentpool", types.SimpleNamespace(Agent=FakeAgent))
    return calls


async def test_chunk_corrections_hit_their_own_lines(llm_calls: list[str]):
    content = "\n".join(f"line {i:02d}" for i in range(1, 13))  # 7 chars + newline each
    config = MarkdownChunkerConfig(min_chunk_size=1, max_chunk_size=32, chunk_overlap=0)
    reader = LLMProofReader(chunker=config, include_diffs=False)
    result = await reader.process(Document(content=content, source_path="x.md"))
    assert len(llm_calls) > 1
    assert result.content == content.upper()
    assert result.metadata["proof_reading"]["corrected_lines"] == list(range(12))


async def test_markdown_sections_hit_their_own_lines(llm_calls: list[str]):
    content = "# A\nfoo bar\nmore\n\n# B\nbaz qux"
    reader = LLMProofReader(chunker=MarkdownChunkerConfig(min_chunk_size=1), include_diffs=False)
    result = await reader.process(Document(content=content, source_path="x.md"))
    assert len(llm_calls) == 2  # noqa: PLR2004
    assert result.content == "# A\nFOO BAR\nMORE\n\n# B\nBAZ QUX"


async def test_markdown_section_headers_are_proof_read(llm_calls: list[str]):
    content = "# intro\nfoo\n\n## next part\n\nbar"
    reader = LLMProofReader(chunker=MarkdownChunkerConfig(min_chunk_size=1), include_diffs=False)
    result = await reader.process(Document(content=content, source_path="x.md"))
    assert result.content == "# INTRO\nFOO\n\n## NEXT PART\n\nBAR"


def test_chunk_that_is_not_in_the_document_raises():
    chunk = TextChunk(content="rewritten", source_doc_id="x", chunk_index=0)
    with pytest.raises(ValueError, match="line positions"):
        chunk_line_spans("original\ntext", [chunk])


# pdfminer (markitdown) separates PDF pages with a form feed, which str.splitlines (used
# by the chunkers) takes as a line break.
FORM_FEED_DOC = "page one a\npage one b\x0cpage two a\npage two b\r\npage two c\n"


@pytest.mark.parametrize(
    "chunker",
    [
        pytest.param(None, id="whole-document"),
        pytest.param(
            MarkdownChunkerConfig(min_chunk_size=1, max_chunk_size=25, chunk_overlap=0),
            id="markdown",
        ),
    ],
)
async def test_line_breaks_other_than_newline_survive(
    llm_calls: list[str], chunker: MarkdownChunkerConfig | None
):
    reader = LLMProofReader(chunker=chunker, include_diffs=False)
    result = await reader.process(Document(content=FORM_FEED_DOC, source_path="x.md"))
    # Only the corrected text changes: the form feed, CRLF and final newline stay.
    assert result.content == FORM_FEED_DOC.upper()


async def test_chunker_of_the_config_is_used(llm_calls: list[str]):
    chunker = MarkdownChunkerConfig(min_chunk_size=1, max_chunk_size=40, chunk_overlap=0)
    config = LLMProofReaderConfig(model="test", chunker=chunker)
    doc = Document(content="# A\n\nalpha\n\n# B\n\nbeta\n")
    result = await config.get_provider().process(doc)
    assert "ALPHA" in result.content
    assert "BETA" in result.content
    assert len(llm_calls) == 2  # noqa: PLR2004


async def test_partial_chunk_failure_keeps_other_corrections_and_waits(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    requests: list[str] = []

    class PartialFailTalk:
        async def extract_multiple(self, text: str, **_: Any) -> list[LineCorrection]:
            requests.append(text)
            number = len(requests)
            await asyncio.sleep(0.01)
            if number == 2:  # noqa: PLR2004
                raise RuntimeError("HTTP 429 of the LLM")
            return [
                LineCorrection(line_number=int(m[1]), corrected=m[2].upper())
                for m in re.finditer(r"^\s*(\d+) \| (.*)$", text, re.MULTILINE)
            ]

    class FakeAgent:
        def __class_getitem__(cls, _: Any) -> type[FakeAgent]:
            return cls

        def __init__(self, **_: Any) -> None:
            self.talk = PartialFailTalk()

    monkeypatch.setitem(sys.modules, "agentpool", types.SimpleNamespace(Agent=FakeAgent))
    doc = Document(content="\n".join(f"# {i}\ntext {i}" for i in range(6)))
    reader = LLMProofReader(chunker=MarkdownChunkerConfig(), include_diffs=False)
    result = await reader.process(doc)

    count_on_return = len(requests)
    await asyncio.sleep(0.05)
    assert len(requests) == count_on_return == 6  # noqa: PLR2004
    assert result.metadata["proof_reading"]["corrections_count"] == 10  # noqa: PLR2004
    assert result.metadata["proof_reading"]["failed_lines"] == [(3, 4)]
    assert "TEXT 0" in result.content
    assert "text 1" in result.content  # chunk 2 failed, left untouched
    assert "TEXT 5" in result.content
    assert "Proof-reading failed for lines 3-4" in caplog.text


async def test_all_chunks_failing_raises(monkeypatch: pytest.MonkeyPatch):
    class AlwaysFailTalk:
        async def extract_multiple(self, text: str, **_: Any) -> list[LineCorrection]:
            raise RuntimeError("upstream unavailable")

    class FakeAgent:
        def __class_getitem__(cls, _: Any) -> type[FakeAgent]:
            return cls

        def __init__(self, **_: Any) -> None:
            self.talk = AlwaysFailTalk()

    monkeypatch.setitem(sys.modules, "agentpool", types.SimpleNamespace(Agent=FakeAgent))
    doc = Document(content="# A\nfoo\n# B\nbar")
    reader = LLMProofReader(chunker=MarkdownChunkerConfig(), include_diffs=False)
    with pytest.raises(RuntimeError, match="upstream unavailable"):
        await reader.process(doc)
