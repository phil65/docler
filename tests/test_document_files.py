"""File names in a markdown document stay within its folder, in both directions."""

from typing import TYPE_CHECKING

import pytest
import upath

from docler.markdown import Document, Image
from docler.markdown.document import _media_path


if TYPE_CHECKING:
    from pathlib import Path


OUTSIDE = ["../notes.png", "images/../../notes.png", "{root}/notes.png", ".", "a\0b.png"]
OTHER_TYPES = [".bashrc", "conftest.py", "Makefile", ".png", "document.md", "app.ts", "a.png.sh"]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A received folder next to a file that isn't part of it."""
    (tmp_path / "notes.png").write_text("private")
    folder = tmp_path / "received"
    (folder / "images").mkdir(parents=True)
    (folder / "images/a.png").write_bytes(b"PNG")
    return folder


def _image(filename: str, content: bytes = b"new") -> Image:
    return Image(id="a", content=content, mime_type="image/png", filename=filename)


@pytest.mark.parametrize("name", [*OUTSIDE, *OTHER_TYPES])
async def test_only_media_files_of_the_folder_are_loaded(folder: Path, name: str):
    if name in OTHER_TYPES:
        (folder / name).write_text("private")
    text = f"![a]({name.format(root=folder.parent.as_posix())})"
    (folder / "document.md").write_text(text)
    doc = await Document.from_directory(folder)
    assert doc.images == []
    assert doc.to_markdown(inline_images=True) == text


@pytest.mark.parametrize("name", ["%2E%2E/notes.png", "..%2Fnotes.png", '../notes.png "title"'])
async def test_encoded_names_do_not_lead_out_of_the_folder(folder: Path, name: str):
    (folder / "document.md").write_text(f"![a]({name})")
    doc = await Document.from_directory(folder)
    assert b"private" not in [image.content for image in doc.images]


@pytest.mark.parametrize(
    "name",
    ["%2e%2e/notes.png", "images/%2e%2e%2F../notes.png", "<%2e%2e/notes.png> 'title'", "a%00b.png"],
)
async def test_refused_encoded_names_are_logged(
    folder: Path, name: str, caplog: pytest.LogCaptureFixture
):
    (folder / "document.md").write_text(f"![a]({name})")
    assert (await Document.from_directory(folder)).images == []
    assert "Not loading" in caplog.text


async def test_exports_create_no_folders_outside(folder: Path):
    doc = Document(content="", images=[_image("../new/a.png"), _image("sub/a.png")])
    await doc.export_to_directory(folder / "out")
    await doc.export_to_markdown_file(folder / "out/x.md", inline_images=False)
    assert (folder / "out/sub/a.png").read_bytes() == b"new"
    assert not (folder / "new").exists()


async def test_symlinks_out_of_the_folder_are_not_loaded(folder: Path):
    try:
        (folder / "a.png").symlink_to(folder.parent / "notes.png")
    except OSError:
        pytest.skip("no permission to create symlinks")
    (folder / "document.md").write_text("![a](a.png)")
    assert (await Document.from_directory(folder)).images == []
    assert (await Document.from_directory(folder.as_uri())).images == []


async def test_images_in_the_folder_are_loaded(folder: Path, monkeypatch: pytest.MonkeyPatch):
    (folder / "document.md").write_text("![a](images/../images/a.png)")
    monkeypatch.chdir(folder)
    for path in (folder, folder.as_uri(), "."):
        doc = await Document.from_directory(path)
        assert [image.content for image in doc.images] == [b"PNG"]


async def test_folders_on_other_storages():
    root = upath.UPath("memory:///docler-test")
    (root / "doc/images").mkdir(parents=True)
    (root / "secret.png").write_bytes(b"private")
    (root / "doc/images/a.png").write_bytes(b"PNG")
    links = ("images/a.png", "../secret.png", "/docler-test/secret.png")
    text = "\n".join(f"![{i}]({link})" for i, link in enumerate(links))
    (root / "doc/document.md").write_text(text)
    doc = await Document.from_directory(root / "doc")
    assert [image.content for image in doc.images] == [b"PNG"]
    outside = Document(content="", images=[_image("../secret.png")])
    await outside.export_to_directory(root / "doc")
    assert (root / "secret.png").read_bytes() == b"private"


@pytest.mark.parametrize("name", [*OUTSIDE, *OTHER_TYPES])
async def test_exports_write_only_media_files_to_their_folder(
    folder: Path, name: str, caplog: pytest.LogCaptureFixture
):
    out = folder / "out"
    out.mkdir()
    if name in OTHER_TYPES:
        (out / name).write_text("private")
    image = _image(name.format(root=folder.parent.as_posix()))
    doc = Document(content="text", images=[image, _image("a.PNG")])
    await doc.export_to_directory(out, md_filename="index.md")
    await doc.export_to_markdown_file(out / "x.md", inline_images=False)
    # One strange name doesn't stop the export of the rest.
    assert (out / "a.PNG").read_bytes() == b"new"
    expected = {"a.PNG", "index.md", "x.md"} | ({name} & {*OTHER_TYPES})
    assert {path.name for path in out.iterdir()} == expected
    if name in OTHER_TYPES:
        assert (out / name).read_text() == "private"
    assert (folder.parent / "notes.png").read_text() == "private"
    assert caplog.text.count("Not saving image") == 2  # noqa: PLR2004


async def test_exporting_again_updates_the_images(tmp_path: Path):
    for content in (b"first", b"second"):
        await Document(content="", images=[_image("a.png", content)]).export_to_directory(tmp_path)
        assert (tmp_path / "a.png").read_bytes() == content


async def test_images_that_were_not_found_replace_nothing(folder: Path, tmp_path: Path):
    (folder / "document.md").write_text("![a](photo.png)")
    out = tmp_path / "out"
    out.mkdir()
    (out / "photo.png").write_text("private")
    await (await Document.from_directory(folder)).export_to_directory(out)
    assert (out / "photo.png").read_text() == "private"


@pytest.mark.parametrize(
    ("name", "allowed"),
    [
        ("x.png", True),
        ("img/my%20x.png", True),
        ("../x.png", False),
        ("%2e%2e/x.png", False),
        ("%252E%252e/x.png", False),
        ("..%2fx.png", False),
        ("admin?.png", False),
        ("admin#.png", False),
    ],
)
def test_names_in_a_web_folder(name: str, allowed: bool):
    # aiohttp would request /docs/x.png for "%2e%2e/x.png".
    folder = upath.UPath("http://example.invalid/docs/a")
    assert (_media_path(folder, name) is not None) == allowed
