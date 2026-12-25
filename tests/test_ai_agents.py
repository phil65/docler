"""The LLM-based components with the real agentpool and a local stand-in for the model."""

import json
import re
from typing import TYPE_CHECKING, Any

import pytest


pytest.importorskip("agentpool")

from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from docler.annotators.ai_document_annotator import AIDocumentAnnotator
from docler.markdown import Document, TextChunk
from docler.models import ChunkedDocument
from docler.processors.ai_processor import LLMProofReader


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from pydantic_ai.messages import ModelMessage
    from pydantic_ai.models.function import AgentInfo


def _text(content: Any) -> str:
    return content if isinstance(content, str) else "\n".join(str(part) for part in content)


def _model(respond: Callable[[str], dict[str, Any]], requests: list[list[str]]) -> Any:
    """A model that records the user prompts of each request and answers the last one."""

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        prompts = [
            _text(p.content) for m in messages for p in m.parts if p.part_kind == "user-prompt"
        ]
        requests.append(prompts)
        answer = json.dumps(respond(prompts[-1]))
        if info.output_tools:
            yield {0: DeltaToolCall(name=info.output_tools[0].name, json_args=answer)}
        else:
            yield answer

    return FunctionModel(stream_function=stream)


def _fix_zeros(prompt: str) -> dict[str, Any]:
    lines = re.findall(r"^\s*(\d+) \| (.*0.*)$", prompt, re.MULTILINE)
    return {
        "instances": [{"line_number": int(n), "corrected": t.replace("0", "o")} for n, t in lines]
    }


@pytest.mark.parametrize("chunker", [None, "markdown"])
async def test_proof_reader_corrects_every_chunk(chunker: Any):
    # The chunks shared one agent: extracting from one reset its output type for the others.
    requests: list[list[str]] = []
    reader = LLMProofReader(_model(_fix_zeros, requests), chunker=chunker, include_diffs=False)
    content = "\n".join(f"# {name}\nw0rd\n" for name in "ABC") + "# D\nword"
    result = await reader.process(Document(content=content))
    assert result.content == content.replace("0", "o")
    assert result.metadata["proof_reading"]["corrections_count"] == 3  # noqa: PLR2004
    assert [len(prompts) for prompts in requests] == [1] * (4 if chunker else 1)


@pytest.mark.parametrize("chunker", [None, "markdown"])
async def test_proof_reader_accepts_text_without_errors(chunker: Any):
    reader = LLMProofReader(_model(_fix_zeros, []), chunker=chunker)
    result = await reader.process(Document(content="# A\nword"))
    assert result.content == "# A\nword"
    assert result.metadata["proof_reading"]["corrections"] == []


async def test_document_annotator_sends_each_chunk_once():
    requests: list[list[str]] = []
    model = _model(lambda _: {"topics": ["t"], "keywords": [], "entities": []}, requests)
    chunks = [TextChunk(content=f"text {i}", source_doc_id="d", chunk_index=i) for i in range(3)]
    await AIDocumentAnnotator(model).annotate(ChunkedDocument(content="text", chunks=chunks))
    assert [len(prompts) for prompts in requests] == [1, 1, 1]
    assert [chunk.metadata["topics"] for chunk in chunks] == [["t"]] * 3
