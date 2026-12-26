"""Content of Image: bytes, however it was given."""

import base64
import io
from typing import TYPE_CHECKING

from PIL import Image as PILImage
import pytest

from docler.chunkers.markdown_chunker import MarkdownChunker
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


async def test_remote_image_urls_are_left_untouched(tmp_path: Path):
    md = tmp_path / "document.md"
    md.write_text("![logo](https://example.com/logo.png)", encoding="utf-8")
    for doc in (await Document.from_file(md), await Document.from_directory(tmp_path)):
        assert doc.content == "![logo](https://example.com/logo.png)"
        assert doc.images == []


async def test_export_creates_image_subfolders(tmp_path: Path):
    src = tmp_path / "doc"
    (src / "images").mkdir(parents=True)
    (src / "images" / "a.png").write_bytes(PNG)
    (src / "document.md").write_text("![fig](images/a.png)", encoding="utf-8")

    doc = await Document.from_directory(src)
    await doc.export_to_directory(tmp_path / "copy")
    await doc.export_to_markdown_file(tmp_path / "copy2" / "x.md", inline_images=False)

    assert (tmp_path / "copy" / "images" / "a.png").read_bytes() == PNG
    assert (tmp_path / "copy2" / "images" / "a.png").read_bytes() == PNG


async def test_image_links_decode_urls_strip_titles_and_keep_missing_links(tmp_path: Path):
    (tmp_path / "a.png").write_bytes(PNG)
    (tmp_path / "a b.png").write_bytes(PNG)
    expected_url = f"data:image/png;base64,{base64.b64encode(PNG).decode()}"

    for link in ("a.png", "a%20b.png", 'a.png "title"'):
        md = tmp_path / "document.md"
        md.write_text(f"![x]({link})", encoding="utf-8")
        doc = await Document.from_file(md)
        assert len(doc.images) == 1
        assert doc.images[0].content == PNG
        assert doc.to_markdown(inline_images=True) == f"![x]({expected_url})"

    missing_md = tmp_path / "missing.md"
    missing_md.write_text("![x](missing.png)", encoding="utf-8")
    missing_doc = await Document.from_file(missing_md)
    assert missing_doc.images == []
    assert missing_doc.to_markdown(inline_images=True) == "![x](missing.png)"

    # Manually constructed empty images are neither inlined nor written to disk.
    empty_doc = Document(
        content="![x](empty.png)",
        images=[Image(id="x", content=b"", mime_type="image/png", filename="empty.png")],
    )
    assert empty_doc.to_markdown(inline_images=True) == "![x](empty.png)"
    await empty_doc.export_to_directory(tmp_path / "out_empty")
    assert not (tmp_path / "out_empty" / "empty.png").exists()


@pytest.mark.parametrize(
    ("link", "filename"),
    [
        ("a%20b.png", "a b.png"),
        ("<a b.png>", "a b.png"),
        ('a.png "title"', "a.png"),
        ("%C3%9C%20a@2x.png", "\u00dc a@2x.png"),
        ("\u00dc%20a.png", "\u00dc a.png"),
        ("%c3%9c.png", "\u00dc.png"),
        ("z%20q.png", "z%20q.png"),
    ],
)
async def test_links_are_loaded_inlined_and_assigned_to_chunks(
    link: str, filename: str, tmp_path: Path
):
    (tmp_path / filename).write_bytes(PNG)
    (tmp_path / "document.md").write_text(f"![x]({link})", encoding="utf-8")
    doc = await Document.from_directory(tmp_path)
    assert [image.filename for image in doc.images] == [filename]
    chunked = await MarkdownChunker().chunk(doc)
    assert [image.filename for image in chunked.chunks[0].images] == [filename]
    data_url = f"data:image/png;base64,{base64.b64encode(PNG).decode()}"
    assert doc.to_markdown(inline_images=True) == f"![x]({data_url})"
    # An exported folder loads again.
    await doc.export_to_directory(tmp_path / "copy")
    copy = await Document.from_directory(tmp_path / "copy")
    assert [image.content for image in copy.images] == [PNG]


async def test_the_file_named_like_the_link_comes_first(tmp_path: Path):
    (tmp_path / "a b.png").write_bytes(b"decoded")
    (tmp_path / "a%20b.png").write_bytes(b"literal")
    (tmp_path / "document.md").write_text("![1](<a b.png>)\n![2](a%20b.png)", encoding="utf-8")
    doc = await Document.from_directory(tmp_path)
    assert [image.content for image in doc.images] == [b"decoded", b"literal"]
    chunked = await MarkdownChunker().chunk(doc)
    assert [image.id for image in chunked.chunks[0].images] == ["1", "2"]


def test_filenames_with_parentheses_are_inlined():
    image = Image(id="x", content=PNG, mime_type="image/png", filename="a(1).png")
    doc = Document(content="![x](a(1).png) ![x](b.png)", images=[image])
    markdown = doc.to_markdown(inline_images=True)
    assert markdown.startswith("![x](data:image/png;base64,")
    assert markdown.endswith(") ![x](b.png)")
