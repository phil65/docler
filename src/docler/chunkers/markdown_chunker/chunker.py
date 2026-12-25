"""Base markdown chunking implementation."""

from typing import TYPE_CHECKING, Any

from docler.chunkers.base import TextChunker
from docler.chunkers.markdown_chunker.utils import assign_images, split_by_headers
from docler.markdown import TextChunk
from docler.markdown.utils import get_line_pages
from docler_config.chunker_configs import MarkdownChunkerConfig


if TYPE_CHECKING:
    from collections.abc import Iterator

    from docler.markdown import Document, Image


def _join(header: str, content: str) -> str:
    return "\n\n".join(part for part in (header, content) if part)


class MarkdownChunker(TextChunker[MarkdownChunkerConfig]):
    """Header-based markdown chunker with fallback to size-based chunks."""

    Config = MarkdownChunkerConfig
    NAME = "markdown"

    def __init__(
        self,
        *,
        min_chunk_size: int = 200,
        max_chunk_size: int = 1500,
        chunk_overlap: int = 50,
    ) -> None:
        """Initialize chunker.

        Args:
            min_chunk_size: Minimum characters per chunk
            max_chunk_size: Maximum characters per chunk
            chunk_overlap: Character overlap between chunks

        Raises:
            ValueError: If chunk_overlap isn't smaller than max_chunk_size.
        """
        if chunk_overlap >= max_chunk_size:
            msg = f"chunk_overlap ({chunk_overlap}) must be smaller than max_chunk_size"
            raise ValueError(msg)
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap

    def _fallback_split(
        self, content: str, images: list[Image]
    ) -> Iterator[tuple[str, list[Image], int]]:
        """Split content by size when no headers exist, with the position of each part."""
        start = 0
        while start < len(content):
            chunk_content = content[start : start + self.max_chunk_size]
            chunk_content, chunk_images = assign_images(chunk_content, images)
            yield chunk_content, chunk_images, start
            if start + self.max_chunk_size >= len(content):
                break  # the overlap alone would just repeat the end
            start += self.max_chunk_size - self.chunk_overlap

    async def split(
        self,
        doc: Document,
        extra_metadata: dict[str, Any] | None = None,
    ) -> list[TextChunk]:
        """Split document into chunks."""
        chunks: list[TextChunk] = []
        chunk_idx = 0

        # Try header-based splitting first
        header_sections = list(split_by_headers(doc.content))
        if not header_sections:
            # Fallback to size-based if no headers
            for content, images, _ in self._fallback_split(doc.content, doc.images):
                chunk = TextChunk(
                    content=content,
                    source_doc_id=doc.source_path or "",
                    chunk_index=chunk_idx,
                    images=images,
                    metadata=dict(extra_metadata or {}),
                )
                chunks.append(chunk)
                chunk_idx += 1
            return chunks

        # Process header sections
        pages = get_line_pages(doc.content)
        for header, content, level, first_line in header_sections:
            page = pages[first_line - 1 if header else first_line]
            meta = {**(extra_metadata or {}), "header": header, "level": level}
            if len(content) > self.max_chunk_size:
                for sub_content, images, start in self._fallback_split(content, doc.images):
                    if start:
                        text_start = start + len(sub_content) - len(sub_content.lstrip())
                        page = pages[first_line + content.count("\n", 0, text_start)]
                    chunk = TextChunk(
                        content=_join(header, sub_content),
                        source_doc_id=doc.source_path or "",
                        chunk_index=chunk_idx,
                        page_number=page,
                        images=images,
                        metadata=dict(meta),
                    )
                    chunks.append(chunk)
                    chunk_idx += 1
            else:
                content, images = assign_images(content, doc.images)
                chunk = TextChunk(
                    content=_join(header, content),
                    source_doc_id=doc.source_path or "",
                    chunk_index=chunk_idx,
                    page_number=page,
                    images=images,
                    metadata=dict(meta),
                )
                chunks.append(chunk)
                chunk_idx += 1

        return chunks
