"""Base markdown chunking implementation."""

from bisect import bisect_right
import re
from typing import TYPE_CHECKING, Any

from docler.chunkers.base import TextChunker
from docler.chunkers.markdown_chunker.utils import assign_images, split_by_headers
from docler.markdown import TextChunk
from docler.markdown.utils import IMAGE_LINK_PATTERN, get_line_pages
from docler_config.chunker_configs import MarkdownChunkerConfig


if TYPE_CHECKING:
    from collections.abc import Iterator

    from docler.markdown import Document, Image


_COMMENT_PATTERN = re.compile(r"<!--.*?-->", re.DOTALL)
_INDIVISIBLE_PATTERN = re.compile(rf"{IMAGE_LINK_PATTERN.pattern}|<!--.*?-->", re.DOTALL)


def _join(header: str, content: str) -> str:
    return "\n\n".join(part for part in (header, content) if part)


def _has_text(text: str) -> bool:
    """Whether text has anything left once HTML comments and whitespace are removed."""
    return bool(_COMMENT_PATTERN.sub("", text).strip())


def _containing_span(
    spans: list[tuple[int, int]],
    starts: list[int],
    pos: int,
) -> tuple[int, int] | None:
    """Return the indivisible span `(a, b)` strictly containing `pos` (`a < pos < b`)."""
    idx = bisect_right(starts, pos) - 1
    if idx >= 0:
        a, b = spans[idx]
        if a < pos < b:
            return (a, b)
    return None


def _find_break(
    content: str,
    start: int,
    limit: int,
    spans: list[tuple[int, int]],
    starts: list[int],
) -> int:
    """Pick a clean break offset in `(start, limit]`, preferring newlines then spaces."""
    min_break = start + (limit - start) // 2
    for chars in ("\n", " \t"):
        for pos in range(limit - 1, min_break - 1, -1):
            if content[pos] in chars and _containing_span(spans, starts, pos + 1) is None:
                return pos + 1
    return limit


def _merge_short_sections(
    sections: list[tuple[str, str, int, int]],
    lines: list[str],
    min_chunk_size: int,
    max_chunk_size: int,
) -> list[tuple[str, str, int, int]]:
    """Merge short sections into the following section using original lines."""
    merged: list[tuple[str, str, int, int]] = []
    for header, content, level, first_line in sections:
        if not header and not _has_text(content):
            continue
        if merged:
            prev_header, prev_content, prev_level, prev_first = merged[-1]
            if len(_join(prev_header, prev_content)) < min_chunk_size:
                end_line = first_line + (content.count("\n") + 1 if content else 0)
                combined_content = "\n".join(lines[prev_first:end_line])
                if len(_join(prev_header, combined_content)) <= max_chunk_size:
                    merged[-1] = (prev_header, combined_content, prev_level, prev_first)
                    continue
        merged.append((header, content, level, first_line))
    return merged


class MarkdownChunker(TextChunker[MarkdownChunkerConfig]):
    """Header-based markdown chunker with fallback to size-based chunks."""

    Config = MarkdownChunkerConfig
    NAME = "markdown"

    def __init__(
        self,
        *,
        min_chunk_size: int = 1,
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
        """Split content by size at clean boundaries, keeping links and comments whole."""
        spans = [(m.start(), m.end()) for m in _INDIVISIBLE_PATTERN.finditer(content)]
        span_starts = [a for a, _ in spans]
        start = 0
        length = len(content)
        while start < length:
            limit = min(start + self.max_chunk_size, length)
            deferred_span: tuple[int, int] | None = None
            if limit >= length:
                end = length
            elif span := _containing_span(spans, span_starts, limit):
                a, b = span
                if a > start:
                    deferred_span = span
                    end = _find_break(content, start, a, spans, span_starts)
                else:
                    # Single link or comment exceeds max_chunk_size: keep it intact.
                    end = b
            else:
                end = _find_break(content, start, limit, spans, span_starts)

            chunk_content = content[start:end]
            chunk_content, chunk_images = assign_images(chunk_content, images)
            yield chunk_content, chunk_images, start
            if end >= length:
                break  # the overlap alone would just repeat the end

            next_start = max(start + 1, end - self.chunk_overlap)
            if deferred_span is not None:
                a, b = deferred_span
                # Less overlap leaves room for the span, but no text may be skipped.
                next_start = min(end, max(next_start, min(a, b - self.max_chunk_size)))
            if span := _containing_span(spans, span_starts, next_start):
                sa, sb = span
                next_start = sb if sb <= end or sa <= start else sa
            start = next_start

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
            return chunks
        if self.min_chunk_size > 1:
            header_sections = _merge_short_sections(
                header_sections,
                doc.content.splitlines(),
                self.min_chunk_size,
                self.max_chunk_size,
            )

        # Process header sections
        pages = get_line_pages(doc.content)
        for header, content, level, first_line in header_sections:
            if not header and not _has_text(content):
                continue
            page_idx = first_line - 1 if header else first_line
            page = pages[page_idx] if page_idx < len(pages) else None
            meta = {**(extra_metadata or {}), "header": header, "level": level}
            if len(content) > self.max_chunk_size:
                for sub_content, images, start in self._fallback_split(content, doc.images):
                    if not _has_text(sub_content) and (not header or start > 0):
                        continue
                    sub_start_line = (
                        (first_line if header else first_line + 1)
                        if start == 0
                        else first_line + content.count("\n", 0, start) + 1
                    )
                    last_pos = start + len(sub_content) - 1
                    if last_pos > start and content[last_pos] == "\n":
                        last_pos -= 1
                    sub_end_line = (
                        sub_start_line
                        if not sub_content
                        else first_line + content.count("\n", 0, last_pos) + 1
                    )
                    if start:
                        text_start = start + len(sub_content) - len(sub_content.lstrip())
                        sub_page_idx = first_line + content.count("\n", 0, text_start)
                        sub_page = pages[sub_page_idx] if sub_page_idx < len(pages) else None
                    else:
                        sub_page = page
                    chunk = TextChunk(
                        content=_join(header, sub_content),
                        source_doc_id=doc.source_path or "",
                        chunk_index=chunk_idx,
                        page_number=sub_page,
                        images=images,
                        metadata={**meta, "start_line": sub_start_line, "end_line": sub_end_line},
                    )
                    chunks.append(chunk)
                    chunk_idx += 1
            else:
                content, images = assign_images(content, doc.images)
                start_line = first_line if header else first_line + 1
                end_line = start_line if not content else first_line + content.count("\n") + 1
                chunk = TextChunk(
                    content=_join(header, content),
                    source_doc_id=doc.source_path or "",
                    chunk_index=chunk_idx,
                    page_number=page,
                    images=images,
                    metadata={**meta, "start_line": start_line, "end_line": end_line},
                )
                chunks.append(chunk)
                chunk_idx += 1

        return chunks
