"""Utils for docling-remote provider."""

import base64
import re
from typing import Any

from docler.log import get_logger
from docler.markdown import Image, create_image_reference, create_page_break


logger = get_logger(__name__)

PAGE_BREAK = "<!-- docling page break -->"
"""Placeholder for page breaks in the markdown (docling can't number them)."""


def number_page_breaks(content: str, pages: list[int]) -> str:
    """Replace the page break placeholders with docler's page breaks, one before each page.

    Args:
        content: Markdown with a `PAGE_BREAK` between each two pages
        pages: Page numbers of the converted pages

    Returns:
        Markdown with numbered page breaks, or without any if there are more pages: docling
        leaves out the breaks of pages without text, so it's unknown which ones are there.
    """
    parts = [part.strip("\n") for part in content.split(PAGE_BREAK)]
    if len(parts) != len(pages):
        msg = "Leaving out the page breaks: docling marked %d page(s) of %d"
        logger.warning(msg, len(parts), len(pages))
        return "\n\n".join(parts)
    marked = [
        create_page_break(next_page=page, newline_separators=1) + part
        for page, part in zip(pages, parts)
    ]
    return "\n".join(marked).lstrip()


def process_response(document: dict[str, Any]) -> tuple[str, list[Image]]:
    content = document["md_content"]
    images: list[Image] = []

    if "![" in content:
        img_pattern = r"!\[([^]]*)\]\(data:image/([^;]+);base64,([^)]+)\)"
        image_counter = 0

        def replace_image(match: re.Match[Any]) -> str:
            nonlocal image_counter
            alt_text = match.group(1) or None
            img_type = match.group(2)
            img_data = match.group(3)

            image_id = f"img-{image_counter}"
            filename = f"{image_id}.{img_type.split('+')[0].removeprefix('x-')}"  # svg+xml, x-emf
            image_counter += 1
            content = base64.b64decode(img_data)
            mime = f"image/{img_type}"
            image = Image(
                id=image_id,
                content=content,
                mime_type=mime,
                filename=filename,
                # docling writes the alt text "Image" for every picture
                description=alt_text if alt_text != "Image" else None,
            )
            images.append(image)
            # The alt text has to be the id: Document finds images by it.
            return create_image_reference(image_id, filename)

        content = re.sub(img_pattern, replace_image, content)
    return content, images
