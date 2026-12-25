import re
from typing import TYPE_CHECKING, Any

from docler.markdown import Image, create_image_reference, create_page_break


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from azure.ai.documentintelligence.models import AnalyzeResult


def to_image(response: Iterator[bytes], i: int) -> Image:
    content = b"".join(response)
    image_id = f"img-{i}"
    filename = f"{image_id}.png"
    return Image(id=image_id, content=content, mime_type="image/png", filename=filename)


def update_content(content: str, images: list[Image]) -> str:
    """Replace Azure's figures with links to their images, followed by the captions.

    The caption becomes the description of the image, too.
    """
    figure_pattern = r"<figure>(.*?)</figure>"
    figure_blocks = re.findall(figure_pattern, content, re.DOTALL)
    for i, block in enumerate(figure_blocks):
        if i < len(images):
            image = images[i]
            img_ref = create_image_reference(image.id, image.filename or "")
            if caption := re.search(r"<figcaption>\s*(.+?)\s*</figcaption>", block, re.DOTALL):
                image.description = caption[1]
                img_ref = f"{img_ref}\n\n{caption[1]}"
            content = content.replace(f"<figure>{block}</figure>", img_ref, 1)
    return content


def get_metadata(result: AnalyzeResult) -> dict[str, Any]:
    metadata = {}
    if result.documents:
        doc = result.documents[0]  # Get first document
        if doc.fields:
            metadata = {
                name: field.get("valueString") or field.get("content", "")
                for name, field in doc.fields.items()
            }
    return metadata


def replace_page_breaks(content: str, pages: Sequence[int] = ()) -> str:
    """Replace Azure's page breaks with docler's, and add one for the first page.

    Args:
        content: Markdown from Azure
        pages: Page numbers of the analyzed pages, counted up from the last one if there
            are more page breaks (from 1 if empty)
    """
    azure_marker = r"<!--\s*PageBreak\s*-->"
    first_page = pages[0] if pages else 1
    page_num = first_page
    following = iter(pages[1:])

    def replace_marker(match: re.Match[str]) -> str:
        nonlocal page_num
        page_num = next(following, page_num + 1)
        return create_page_break(next_page=page_num, newline_separators=1)

    processed_content = re.sub(azure_marker, replace_marker, content)
    first_page_marker = create_page_break(next_page=first_page, newline_separators=1).lstrip()
    return first_page_marker + processed_content
