"""AI-based markdown chunking implementation."""

from typing import TYPE_CHECKING, Any

from docler.chunkers.ai_chunker.models import Chunk
from docler.chunkers.markdown_chunker.utils import assign_images
from docler.log import get_logger
from docler.markdown import TextChunk
from docler.markdown.utils import get_line_pages


if TYPE_CHECKING:
    from docler.markdown import Document

logger = get_logger(__name__)


def add_line_numbers(text: str) -> str:
    """Add line numbers to text."""
    lines = text.splitlines()
    return "\n".join(f"{i + 1:3d} | {line}" for i, line in enumerate(lines))


def normalize_chunks(chunks: list[Chunk], num_lines: int) -> list[Chunk]:
    """Validate, clamp, sort, and fill gaps in model-returned chunk ranges.

    Args:
        chunks: Chunk definitions returned by the LLM (1-based inclusive line ranges).
        num_lines: Total number of lines in the document.

    Returns:
        Non-empty, ordered chunks whose ranges cover every line in ``[1, num_lines]``.
    """
    if num_lines == 0:
        return []

    valid: list[Chunk] = []
    for chunk in chunks:
        start, end = chunk.start_row, chunk.end_row
        if start > end:
            logger.warning(
                "AIChunker received reversed line range (%d, %d); swapping",
                start,
                end,
            )
            start, end = end, start

        if end < 1 or start > num_lines:
            logger.warning(
                "AIChunker dropped out-of-bounds line range (%d, %d) for %d-line document",
                start,
                end,
                num_lines,
            )
            continue

        clamped_start = max(1, start)
        clamped_end = min(num_lines, end)
        if (clamped_start, clamped_end) != (start, end):
            logger.warning(
                "AIChunker clamped line range (%d, %d) to (%d, %d) for %d-line document",
                start,
                end,
                clamped_start,
                clamped_end,
                num_lines,
            )

        valid.append(chunk.model_copy(update={"start_row": clamped_start, "end_row": clamped_end}))

    valid.sort(key=lambda c: (c.start_row, c.end_row))

    result: list[Chunk] = []
    cursor = 1
    for chunk in valid:
        if chunk.start_row > cursor:
            logger.warning(
                "AIChunker filling uncovered lines %d-%d with a separate chunk",
                cursor,
                chunk.start_row - 1,
            )
            result.append(
                Chunk(
                    start_row=cursor,
                    end_row=chunk.start_row - 1,
                    keywords=[],
                    references=[],
                )
            )
        result.append(chunk)
        cursor = max(cursor, chunk.end_row + 1)

    if cursor <= num_lines:
        logger.warning(
            "AIChunker filling uncovered lines %d-%d with a separate chunk",
            cursor,
            num_lines,
        )
        result.append(
            Chunk(
                start_row=cursor,
                end_row=num_lines,
                keywords=[],
                references=[],
            )
        )

    return result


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
