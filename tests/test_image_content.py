"""Content of Image: bytes, however it was given."""

import base64
import io
from typing import TYPE_CHECKING

from PIL import Image as PILImage
import pytest

from docler.chunkers.markdown_chunker import MarkdownChunker
from docler.markdown import Document, Image
from docler.markdown.utils import IMAGE_LINK_PATTERN, image_link_names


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


async def test_from_file_repeated_empty_alt_and_parentheses(tmp_path: Path):
    for name in ("a.png", "b.png", "c (1).png"):
        (tmp_path / name).write_bytes(PNG)

    async def load_and_check(markdown: str) -> tuple[Document, list[str], list[str]]:
        md_file = tmp_path / "document.md"
        md_file.write_text(markdown, encoding="utf-8")
        doc = await Document.from_file(md_file)
        out = tmp_path / f"out-{abs(hash(markdown))}"
        await doc.export_to_directory(out)
        chunks = await MarkdownChunker().split(doc)
        exported = sorted(p.name for p in out.glob("*.png"))
        in_chunks = [i.filename or "" for c in chunks for i in c.images]
        return doc, exported, in_chunks

    # Repeated alt text on two different files loads both with distinct IDs.
    doc, exported, in_chunks = await load_and_check("![image](a.png) ![image](b.png)")
    assert exported == ["a.png", "b.png"]
    assert in_chunks == ["a.png", "b.png"]
    assert len({img.id for img in doc.images}) == 2  # noqa: PLR2004
    assert doc.to_markdown(inline_images=True).count("data:image/png;base64,") == 2  # noqa: PLR2004

    # Same file referenced with two different alt texts is loaded once, both links inline.
    doc, exported, in_chunks = await load_and_check("![one](a.png) ![two](a.png)")
    assert len(doc.images) == 1
    assert exported == ["a.png"]
    assert in_chunks == ["a.png"]
    assert doc.to_markdown(inline_images=True).count("data:image/png;base64,") == 2  # noqa: PLR2004

    # Empty alt text loads, exports, chunks, and inlines.
    doc, exported, in_chunks = await load_and_check("![](a.png)")
    assert exported == ["a.png"]
    assert in_chunks == ["a.png"]
    assert doc.images[0].id
    assert doc.to_markdown(inline_images=True).startswith("![](data:image/png;base64,")

    # Filename containing balanced parentheses loads, exports, chunks, and inlines.
    doc, exported, in_chunks = await load_and_check("![x](c (1).png)")
    assert exported == ["c (1).png"]
    assert in_chunks == ["c (1).png"]
    assert doc.to_markdown(inline_images=True).startswith("![x](data:image/png;base64,")


@pytest.mark.parametrize("link", ["![x](fig(1.png)", '![x](fig(1.png\n"A title")'])
async def test_from_file_unbalanced_parenthesis_and_title_on_next_line(tmp_path: Path, link: str):
    (tmp_path / "fig(1.png").write_bytes(PNG)
    md_file = tmp_path / "document.md"
    md_file.write_text(f"{link} text (more)", encoding="utf-8")
    doc = await Document.from_file(md_file)
    assert [i.filename for i in doc.images] == ["fig(1.png"]
    [chunk] = await MarkdownChunker().split(doc)
    assert chunk.images == doc.images
    inlined = doc.to_markdown(inline_images=True)
    assert inlined.startswith("![x](data:image/png;base64,")
    assert inlined.endswith(" text (more)")


@pytest.mark.parametrize("link", ['![x](fig(1).png\n"A title")', '![x](fig(1).png\n"A title (1)")'])
async def test_from_file_parentheses_and_title_on_next_line(tmp_path: Path, link: str):
    (tmp_path / "fig(1).png").write_bytes(PNG)
    md_file = tmp_path / "document.md"
    md_file.write_text(f"{link} text", encoding="utf-8")
    doc = await Document.from_file(md_file)
    assert [i.filename for i in doc.images] == ["fig(1).png"]
    assert doc.to_markdown(inline_images=True).endswith(") text")


@pytest.mark.parametrize(
    "text",
    [
        "![broken](foo.png ![ok](b.png)",
        "![broken](foo.png\n![ok](b.png)",
        "(see ![broken](foo.png and ![ok](b.png))",
        '![broken](foo.png\n"draft\n\nImportant.\n\n![ok](b.png)\n\n(height 5")',
    ],
)
async def test_from_file_unclosed_link_keeps_what_follows(tmp_path: Path, text: str):
    for name in ("foo.png", "b.png"):
        (tmp_path / name).write_bytes(PNG)
    md_file = tmp_path / "document.md"
    md_file.write_text(text, encoding="utf-8")
    doc = await Document.from_file(md_file)
    assert [i.filename for i in doc.images] == ["b.png"]
    before, after = text.split("![ok](b.png)")
    inlined = doc.to_markdown(inline_images=True)
    assert inlined.startswith(f"{before}![ok](data:")
    assert inlined.endswith(f"){after}")


@pytest.mark.parametrize(
    "target",
    [
        "a.png",
        "\na.png",
        "a.png\n",
        "<a.png>",
        "\n<a.png>",
        "<a.png>\n",
        'a.png "A (nice) title"',
        'a.png "title"\n',
        'a.png\r\n"title"\r',
        "<a.png>\n'title'",
    ],
)
def test_image_link_with_line_breaks(target: str):
    [match] = IMAGE_LINK_PATTERN.finditer(f"![x]({target}) (more)")
    assert match[2] == target
    assert image_link_names(target) == ("a.png",)


def test_image_links_are_found_in_linear_time():
    """Each unclosed link only reads up to the next one: quadratic takes over a minute."""
    for part in ("![a](", '![a](x\n"', "![a](\n", "![a](x(y"):
        assert list(IMAGE_LINK_PATTERN.finditer(part * 50_000)) == []
    for part in (" ", "(", "\n", '"'):
        assert list(IMAGE_LINK_PATTERN.finditer("![a](" + part * 50_000)) == []
    [match] = IMAGE_LINK_PATTERN.finditer("![a](" + "(x)" * 50_000)
    assert match[2] == "(x"


async def test_from_file_base64_without_padding(tmp_path: Path):
    md_file = tmp_path / "document.md"
    md_file.write_text("![x](data:image/png;base64,YWI)", encoding="utf-8")
    doc = await Document.from_file(md_file)
    assert [i.content for i in doc.images] == [b"ab"]


async def test_from_file_data_urls_percent_encoded_and_malformed(tmp_path: Path):
    svg_md = tmp_path / "svg.md"
    svg_md.write_text("![logo](data:image/svg+xml,%3Csvg/%3E)", encoding="utf-8")
    svg_doc = await Document.from_file(svg_md)
    assert len(svg_doc.images) == 1
    assert svg_doc.images[0].mime_type == "image/svg+xml"
    assert svg_doc.images[0].content == b"<svg/>"

    for bad_md_text in (
        "![logo](data:image/png)",
        "![logo](data:image/png;base64,!!!not-base64!!!)",
        "![logo](data:not_a_mime_type,hello)",
    ):
        bad_md = tmp_path / "bad.md"
        bad_md.write_text(bad_md_text, encoding="utf-8")
        bad_doc = await Document.from_file(bad_md)
        assert bad_doc.images == []
        assert bad_doc.content == bad_md_text


def test_inline_images_matches_custom_alt_text():
    image = Image(id="img-0", content=PNG, mime_type="image/jpeg", filename="img-0.jpg")
    doc = Document(content="![Revenue chart](img-0.jpg)", images=[image])
    inlined = doc.to_markdown(inline_images=True)
    assert inlined.startswith("![Revenue chart](data:image/jpeg;base64,")
