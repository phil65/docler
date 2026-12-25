"""Content of Image: bytes, however it was given."""

import base64
import io
from typing import TYPE_CHECKING

from PIL import Image as PILImage
import pytest

from docler.markdown import Document, Image


if TYPE_CHECKING:
    from pathlib import Path


SVG = b'<svg xmlns="http://www.w3.org/2000/svg"/>'


def _png() -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", (3, 2), "red").save(buffer, "PNG")
    return buffer.getvalue()


PNG = _png()


@pytest.mark.parametrize("data", [PNG, SVG], ids=["png", "svg"])
def test_base64_is_decoded(data: bytes):
    encoded = base64.b64encode(data).decode()
    wrapped = base64.encodebytes(data).decode()  # with line breaks
    for content in (data, encoded, wrapped, f"data:image/png;base64,{encoded}"):
        image = Image(id="i", content=content, mime_type="image/png")
        assert image.content == data
        assert image.to_base64() == encoded
        assert image.dimensions == ((3, 2) if data == PNG else None)


def test_other_text_is_kept():
    image = Image(id="i", content=SVG.decode(), mime_type="image/svg+xml")
    assert image.content == SVG


def test_json_dump_can_be_loaded():
    image = Image(id="i", content=PNG, mime_type="image/png")
    assert Image.model_validate_json(image.model_dump_json()).content == PNG
    assert image.model_dump()["content"] == PNG


async def test_inline_images_survive_a_round_trip(tmp_path: Path):
    image = Image(id="i", content=PNG, mime_type="image/png", filename="i.png")
    doc = Document(content="![i](i.png)", images=[image])
    await doc.export_to_markdown_file(tmp_path / "doc.md")
    loaded = await Document.from_file(tmp_path / "doc.md")
    assert [(i.id, i.mime_type, i.content) for i in loaded.images] == [("i", "image/png", PNG)]


@pytest.mark.parametrize("content", [PNG, base64.b64encode(PNG).decode()], ids=["bytes", "base64"])
async def test_image_files_are_exported(content: bytes | str, tmp_path: Path):
    image = Image(id="i", content=content, mime_type="image/png", filename="i.png")
    doc = Document(content="![i](i.png)", images=[image])
    await doc.export_to_directory(tmp_path / "a")
    await doc.export_to_markdown_file(tmp_path / "b" / "doc.md", inline_images=False)
    assert (tmp_path / "a" / "i.png").read_bytes() == PNG
    assert (tmp_path / "b" / "i.png").read_bytes() == PNG
