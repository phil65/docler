"""AI-based markdown chunking implementation."""

from typing import TYPE_CHECKING, Any

from docler.chunkers.markdown_chunker.utils import assign_images
from docler.markdown import TextChunk
from docler.markdown.utils import get_line_pages


if TYPE_CHECKING:
    from docler.chunkers.ai_chunker.models import Chunk
    from docler.markdown import Document


def add_line_numbers(text: str) -> str:
    """Add line numbers to text."""
    lines = text.splitlines()
    return "\n".join(f"{i + 1:3d} | {line}" for i, line in enumerate(lines))


def create_text_chunk(
    doc: Document,
    chunk: Chunk,
    chunk_idx: int,
    extra_metadata: dict[str, Any] | None = None,
) -> TextChunk:
    """Create a TextChunk from chunk definition."""
    lines = doc.content.splitlines()
    chunk_lines = lines[chunk.start_row - 1 : chunk.end_row]
    chunk_text = "\n".join(chunk_lines)
    base = extra_metadata or {}
    metadata = {
        **base,
        "keywords": chunk.keywords,
        "references": chunk.references,
        "start_line": chunk.start_row,
        "end_line": chunk.end_row,
    }
    _, chunk_images = assign_images(chunk_text, doc.images)
    pages = get_line_pages(doc.content)[chunk.start_row - 1 : chunk.end_row]
    return TextChunk(
        content=chunk_text,
        source_doc_id=doc.source_path or "",
        chunk_index=chunk_idx,
        page_number=pages[0] if pages else None,
        images=chunk_images,
        metadata=metadata,
    )
