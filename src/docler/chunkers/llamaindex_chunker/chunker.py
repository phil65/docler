"""LlamaIndex-based text chunking implementation."""

from bisect import bisect_right
from itertools import accumulate
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from docler.chunkers.base import TextChunker
from docler.chunkers.markdown_chunker.utils import assign_images
from docler.log import get_logger
from docler.markdown import TextChunk
from docler.markdown.utils import get_line_pages
from docler_config.chunker_configs import LlamaIndexChunkerConfig


if TYPE_CHECKING:
    from llama_index.core.node_parser import NodeParser
    from llama_index.core.schema import BaseNode

    from docler.markdown import Document


logger = get_logger(__name__)

ChunkerType = Literal["sentence", "token", "fixed", "markdown"]


class LlamaIndexChunker(TextChunker[LlamaIndexChunkerConfig]):
    """Text chunker using LlamaIndex chunkers.

    This is a wrapper around LlamaIndex's chunking functionality,
    allowing dynamic import to avoid a fixed dependency.
    """

    Config = LlamaIndexChunkerConfig
    NAME = "llamaindex"
    REQUIRED_PACKAGES: ClassVar = {"llama-index"}

    def __init__(
        self,
        *,
        chunker_type: ChunkerType = "markdown",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        include_metadata: bool = True,
        include_prev_next_rel: bool = False,
    ) -> None:
        """Initialize the LlamaIndex chunker.

        Args:
            chunker_type: Which LlamaIndex chunker to use ("fixed" is the same as "token")
            chunk_size: Target size of chunks in appropriate units
            chunk_overlap: Overlap between chunks
            include_metadata: Whether to include document metadata in chunks
            include_prev_next_rel: Whether to track relationships between chunks
        """
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.chunker_type = chunker_type
        self.include_metadata = include_metadata
        self.include_prev_next_rel = include_prev_next_rel

    def _get_llama_chunker(self) -> NodeParser:
        """Dynamically import and create a LlamaIndex chunker.

        Returns:
            The appropriate LlamaIndex chunker instance based on configuration

        Raises:
            ImportError: If llama-index isn't installed
        """
        if self.chunker_type == "sentence":
            from llama_index.core.node_parser import SentenceSplitter

            return SentenceSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                include_metadata=self.include_metadata,
                include_prev_next_rel=self.include_prev_next_rel,
            )
        if self.chunker_type in {"token", "fixed"}:
            from llama_index.core.node_parser import TokenTextSplitter

            return TokenTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                include_metadata=self.include_metadata,
                include_prev_next_rel=self.include_prev_next_rel,
            )
        # markdown as default
        from llama_index.core.node_parser import MarkdownNodeParser

        return MarkdownNodeParser(
            include_metadata=self.include_metadata,
            include_prev_next_rel=self.include_prev_next_rel,
        )

    def _split_markdown_nodes(self, nodes: list[BaseNode]) -> list[BaseNode]:
        """Split markdown sections exceeding `chunk_size` with TokenTextSplitter."""
        from llama_index.core.node_parser import TokenTextSplitter
        from llama_index.core.schema import TextNode

        class SectionSplitter(TokenTextSplitter):
            """Limits the text only: long metadata must not make a section fail."""

            def split_text_metadata_aware(self, text: str, metadata_str: str) -> list[str]:
                return self.split_text(text)

        # A chunk_size below the default overlap is valid for this type; the splitter
        # raises for it, so use the ratio of the defaults then.
        fits = self.chunk_overlap < self.chunk_size
        splitter = SectionSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap if fits else self.chunk_size // 5,
            include_metadata=self.include_metadata,
            include_prev_next_rel=self.include_prev_next_rel,
        )
        result: list[BaseNode] = []
        for node in nodes:
            node_text = node.get_content()
            if not node_text:
                result.append(node)
                continue
            sub_nodes = splitter([node])
            if len(sub_nodes) <= 1:
                result.append(node)
                continue
            node_start = getattr(node, "start_char_idx", None)
            cursor = 0
            for sub in sub_nodes:
                if node_start is not None and isinstance(sub, TextNode):
                    sub_text = sub.get_content()
                    pos = node_text.find(sub_text, cursor)
                    if pos == -1:
                        pos = node_text.find(sub_text)
                    if pos != -1:
                        sub.start_char_idx = node_start + pos
                        sub.end_char_idx = node_start + pos + len(sub_text)
                        cursor = pos + 1
                result.append(sub)
        return result

    async def split(
        self,
        doc: Document,
        extra_metadata: dict[str, Any] | None = None,
    ) -> list[TextChunk]:
        """Split document into chunks using LlamaIndex.

        Args:
            doc: Document to split
            extra_metadata: Additional metadata to include in chunks

        Returns:
            List of text chunks

        Raises:
            ImportError: If llama-index isn't installed
        """
        from llama_index.core import schema

        meta = {
            "source": doc.source_path or "",
            "title": doc.title or "",
            **(extra_metadata or {}),
        }
        llama_doc = schema.Document(text=doc.content, metadata=meta)
        chunker = self._get_llama_chunker()
        nodes = chunker.get_nodes_from_documents([llama_doc])
        if self.chunker_type == "markdown":
            nodes = self._split_markdown_nodes(nodes)
        pages = get_line_pages(doc.content)
        line_ends = list(accumulate(map(len, doc.content.splitlines(keepends=True))))
        chunks = []
        for i, node in enumerate(nodes):
            start = getattr(node, "start_char_idx", None)
            end = getattr(node, "end_char_idx", None)
            line = (
                None
                if start is None or not line_ends
                else min(bisect_right(line_ends, start), len(line_ends) - 1)
            )
            metadata = {**node.metadata}
            metadata["relationships"] = node.relationships
            if line is not None:
                metadata["start_line"] = line + 1
                if isinstance(end, int) and end > start:
                    end_idx = min(bisect_right(line_ends, end - 1), len(line_ends) - 1)
                    metadata["end_line"] = end_idx + 1
                else:
                    metadata["end_line"] = line + 1 + node.get_content().count("\n")
            _, chunk_images = assign_images(node.get_content(), doc.images)
            chunk = TextChunk(
                content=node.get_content(),
                source_doc_id=doc.source_path or "",
                chunk_index=i,
                page_number=None if line is None or line >= len(pages) else pages[line],
                images=chunk_images,
                metadata={**(extra_metadata or {}), **metadata},
            )
            chunks.append(chunk)

        return chunks


if __name__ == "__main__":
    import asyncio

    from docler.markdown import Document

    async def main() -> None:
        # Example usage
        doc = Document(
            source_path="example.txt",
            content="# This is an example\n\nSample content here.",
        )
        chunker = LlamaIndexChunker(chunker_type="markdown")
        chunks = await chunker.split(doc)
        for chunk in chunks:
            print(f"Chunk {chunk.chunk_index}:\n{chunk.content}\n")

    asyncio.run(main())
