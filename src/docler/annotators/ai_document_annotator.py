"""AI-powered document and chunk metadata annotation."""

import asyncio
from typing import TYPE_CHECKING, ClassVar

import anyenv
from schemez import Schema

from docler.annotators.base import Annotator
from docler.common_types import DEFAULT_ANNOTATOR_MODEL
from docler_config.annotator_configs import (
    DEFAULT_DOC_PROMPT_TEMPLATE,
    DEFAULT_DOC_SYSTEM_PROMPT,
    AIDocumentAnnotatorConfig,
)


if TYPE_CHECKING:
    from docler.markdown import TextChunk
    from docler.models import ChunkedDocument


class DefaultMetadata(Schema):
    """Default metadata for a document or chunk."""

    topics: list[str]
    """Topics/categories."""

    keywords: list[str]
    """Keywords."""

    entities: list[str]
    """Main entities."""


class AIDocumentAnnotator[TMetadata: Schema = DefaultMetadata](
    Annotator[AIDocumentAnnotatorConfig]
):
    """AI-based document and chunk annotator.

    Enhances documents and chunks with metadata.

    Type Parameters:
        TMetadata: Type of metadata model to use. Must be a schemez Schema.
    """

    Config = AIDocumentAnnotatorConfig
    REQUIRED_PACKAGES: ClassVar = {"agentpool"}

    def __init__(
        self,
        model: str | None = None,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        metadata_model: type[TMetadata] = DefaultMetadata,  # type: ignore
        max_context_length: int = 1500,
        batch_size: int = 5,
    ) -> None:
        """Initialize the AI document annotator.

        Args:
            model: LLM model to use for annotation
            system_prompt: Optional custom prompt for annotation
            user_prompt: Optional custom prompt for annotation
            metadata_model: Pydantic model class for metadata structure
            max_context_length: Maximum length of context for annotation
            batch_size: Number of chunks to process in parallel
        """
        super().__init__()
        self.model = model or DEFAULT_ANNOTATOR_MODEL
        self.system_prompt = system_prompt or DEFAULT_DOC_SYSTEM_PROMPT
        self.user_prompt = user_prompt or DEFAULT_DOC_PROMPT_TEMPLATE
        self.metadata_model = metadata_model
        self.max_context_length = max_context_length
        self.batch_size = batch_size

    async def annotate(self, document: ChunkedDocument) -> ChunkedDocument:
        """Annotate document and chunks with AI-generated metadata.

        Args:
            document: Chunked document to annotate

        Returns:
            Document with enhanced metadata
        """
        from agentpool import Agent

        # Get a condensed version of the document for context
        context = (
            document.content[: self.max_context_length] + "..."
            if self.max_context_length and len(document.content) > self.max_context_length
            else document.content
        )

        semaphore = asyncio.Semaphore(self.batch_size)

        async def annotate_chunk(chunk: TextChunk) -> None:
            # One agent per chunk: it would send its history (the other chunks) along.
            agent = Agent(
                model=self.model,
                system_prompt=self.system_prompt,
                output_type=self.metadata_model,
            )
            prompt = self.user_prompt.format(context=context, chunk=chunk.content)
            try:
                async with semaphore:
                    result = await agent.run(prompt)
            except Exception:
                # One failing chunk must not drop the others' results.
                self.logger.exception("Error annotating chunk %s", chunk.chunk_index)
                return
            chunk.metadata |= result.content.model_dump()

        await anyenv.gather(*(annotate_chunk(chunk) for chunk in document.chunks))
        return document


if __name__ == "__main__":
    import asyncio

    from docler.models import ChunkedDocument

    async def main() -> None:
        text = "Test"
        annotator = AIDocumentAnnotator[DefaultMetadata]()
        chunked_doc = ChunkedDocument(content=text)
        result = await annotator.annotate(chunked_doc)
        print(result)

    asyncio.run(main())
