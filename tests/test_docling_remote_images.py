"""Images embedded in the markdown of docling-serve."""

import base64
from typing import TYPE_CHECKING

from docler.converters.docling_remote_provider.utils import process_response
from docler.markdown import Document


if TYPE_CHECKING:
    from pathlib import Path


def _embedded(alt: str, data: bytes) -> str:
    return f"![{alt}](data:image/png;base64,{base64.b64encode(data).decode()})"


async def test_images_can_be_inlined_and_reloaded(tmp_path: Path):
    # docling writes the alt text "Image" for every picture
    markdown = f"{_embedded('Image', b'one')}\n\n{_embedded('Image', b'two')}"
    content, images = process_response({"md_content": markdown})
    assert content == "![img-0](img-0.png)\n\n![img-1](img-1.png)"
    doc = Document(content=content, images=images)
    assert doc.to_markdown(inline_images=True).count("data:image/png;base64,") == 2  # noqa: PLR2004
    await doc.export_to_directory(tmp_path)
    loaded = await Document.from_directory(tmp_path)
    assert [(i.id, i.content) for i in loaded.images] == [("img-0", b"one"), ("img-1", b"two")]


def test_other_alt_texts_become_the_description():
    markdown = " ".join(_embedded(alt, b"x") for alt in ("Image", "", "A chart"))
    content, images = process_response({"md_content": markdown})
    assert [i.description for i in images] == [None, None, "A chart"]
    assert "![img-2](img-2.png)" in content


def test_file_names_have_a_plain_extension():
    content, images = process_response({"md_content": "![](data:image/svg+xml;base64,PHN2Zy8+)"})
    assert content == "![img-0](img-0.svg)"
    assert images[0].mime_type == "image/svg+xml"
