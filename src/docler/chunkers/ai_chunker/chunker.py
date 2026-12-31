"""AI-based markdown chunking implementation."""

from typing import TYPE_CHECKING, Any, ClassVar

from docler.chunkers.ai_chunker.models import Chunk, Chunks
from docler.chunkers.ai_chunker.utils import (
    add_line_numbers,
    create_text_chunk,
    normalize_chunks,
)
from docler.chunkers.base import TextChunker
from docler.common_types import DEFAULT_CHUNKER_MODEL
from docler_config.chunker_configs import (
    DEFAULT_CHUNKER_SYSTEM_PROMPT,
    DEFAULT_CHUNKER_USER_TEMPLATE,
    AiChunkerConfig,
)


if TYPE_CHECKING:
    from docler.markdown import Document, TextChunk


class AIChunker(TextChunker[AiChunkerConfig]):
    """LLM-based document chunker."""

    NAME = "ai"
    REQUIRED_PACKAGES: ClassVar = {"agentpool"}
    Config = AiChunkerConfig

    def __init__(
        self,
        model: str | None = None,
        user_prompt: str | None = None,
        system_prompt: str | None = None,
    ) -> None:
        """Initialize the AI chunker.

        Args:
            model: LLM model to use
            user_prompt: User prompt to use
            system_prompt: System prompt to use
        """
        self.model = model or DEFAULT_CHUNKER_MODEL
        self.user_prompt = user_prompt or DEFAULT_CHUNKER_USER_TEMPLATE
        self.system_prompt = system_prompt or DEFAULT_CHUNKER_SYSTEM_PROMPT

    async def _get_chunks(self, text: str) -> Chunks:
        """Get chunk definitions from LLM."""
        from agentpool import Agent

        numbered_text = add_line_numbers(text)
        # agent: agentpool.StructuredAgent[None, Chunks] = agentpool.Agent[None](
        #     model=self.model,
        #     system_prompt=self.system_prompt,
        # ).to_structured(Chunks)
        # prompt = CHUNKING_PROMPT.format(numbered_text=numbered_text)
        # response = await agent.run(prompt)
        agent: Agent[None] = Agent[None](model=self.model, system_prompt=self.system_prompt)
        # Not `format`: clients send the prompt, "{numbered_text:>9999999999}" takes all memory.
        prompt = self.user_prompt.replace("{numbered_text}", numbered_text)
        chunks = await agent.talk.extract_multiple(text, Chunk, prompt=prompt)
        return Chunks(chunks=chunks)

    async def split(
        self,
        doc: Document,
        extra_metadata: dict[str, Any] | None = None,
    ) -> list[TextChunk]:
        """Split document into chunks using LLM analysis."""
        chunks = await self._get_chunks(doc.content)
        normalized = normalize_chunks(chunks.chunks, len(doc.content.splitlines()))
        return [
            create_text_chunk(doc, chunk, i, extra_metadata) for i, chunk in enumerate(normalized)
        ]


if __name__ == "__main__":
    import asyncio

    from docler.markdown import Document

    async def main() -> None:
        # Example usage
        doc = Document(source_path="example.txt", content=DEFAULT_CHUNKER_SYSTEM_PROMPT)
        chunker = AIChunker()
        chunks = await chunker.split(doc)
        print(chunks)

    asyncio.run(main())
