"""Base markdown chunking implementation."""

import re
from typing import TYPE_CHECKING

from docler.markdown.utils import image_link_names


if TYPE_CHECKING:
    from collections.abc import Iterator

    from docler.markdown import Image


def assign_images(content: str, all_images: list[Image]) -> tuple[str, list[Image]]:
    """Find images referenced in content and assign them to chunk.

    Returns:
        Tuple of (content, chunk_images)
    """
    chunk_images: list[Image] = []
    image_pattern = r"!\[([^\]]*)\]\(([^)]+)\)"

    for match in re.finditer(image_pattern, content):
        for name in image_link_names(match.group(2)):
            if image := next((i for i in all_images if i.filename == name), None):
                chunk_images.append(image)
                break

    # An image the text refers to twice is still one image.
    return content, list({id(image): image for image in chunk_images}.values())


def _fence_marker(line: str) -> str | None:
    """The fence (like "```" or "~~~~") a code fence line opens or closes with, else None."""
    # Backticks again later in the line make it inline code (```x```).
    if match := re.match(r"^ {0,3}(`{3,}(?=[^`]*$)|~{3,})", line):
        return match.group(1)
    return None


def split_by_headers(text: str) -> Iterator[tuple[str, str, int, int]]:
    """Split text by markdown headers.

    Lines starting with `#` inside fenced code blocks are not headers. A header directly
    followed by another one gets a section with empty content.

    Returns:
        Iterator of (header, content, level, index of the first content line) tuples
    """
    # Matches markdown headers (# to ######)
    header_pattern = r"^(#{1,6})\s+(.+)$"
    current_header = ""
    current_level = 0
    current_content: list[str] = []
    first_line = 0
    fence: str | None = None  # the marker of the open code fence

    for i, line in enumerate(text.splitlines()):
        if marker := _fence_marker(line):
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
        if fence is None and (match := re.match(header_pattern, line)):
            # Yield previous section if exists
            if current_content or current_header:
                yield current_header, "\n".join(current_content), current_level, first_line
                current_content = []

            current_level = len(match.group(1))
            current_header = match.group(2)
            first_line = i + 1
        else:
            current_content.append(line)
    if current_content or current_header:
        yield current_header, "\n".join(current_content), current_level, first_line
