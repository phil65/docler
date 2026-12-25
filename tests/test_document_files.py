"""File names in a markdown document stay within its folder, in both directions."""

from typing import TYPE_CHECKING

import pytest
import upath

from docler.markdown import Document, Image


if TYPE_CHECKING:
    from pathlib import Path


OUTSIDE = ["../notes.txt", "images/../../notes.txt", "{root}/notes.txt", ".", "a\0b"]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A received folder next to a file that isn't part of it."""
    (tmp_path / "notes.txt").write_text("private")
    folder = tmp_path / "received"
    (folder / "images").mkdir(parents=True)
    (folder / "images/a.png").write_bytes(b"PNG")
    return folder


def _image(filename: str) -> Image:
    return Image(id="a", content=b"new", mime_type="image/png", filename=filename)


@pytest.mark.parametrize("name", OUTSIDE)
async def test_images_outside_of_the_folder_are_not_loaded(folder: Path, name: str):
    text = f"![a]({name.format(root=folder.parent.as_posix())})"
    (folder / "document.md").write_text(text)
    doc = await Document.from_directory(folder)
    assert doc.images == []
    assert doc.to_markdown(inline_images=True) == text


@pytest.mark.parametrize("name", ["%2E%2E/notes.txt", "..%2Fnotes.txt", '../notes.txt "title"'])
async def test_encoded_names_do_not_lead_out_of_the_folder(folder: Path, name: str):
    (folder / "document.md").write_text(f"![a]({name})")
    doc = await Document.from_directory(folder)
    assert b"private" not in [image.content for image in doc.images]


async def test_symlinks_out_of_the_folder_are_not_loaded(folder: Path):
    try:
        (folder / "a.png").symlink_to(folder.parent / "notes.txt")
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
    with pytest.raises(ValueError, match="leads out of"):
        await outside.export_to_directory(root / "doc")
    assert (root / "secret.png").read_bytes() == b"private"


@pytest.mark.parametrize("name", OUTSIDE)
async def test_exports_write_only_to_their_folder(folder: Path, name: str):
    image = _image(name.format(root=folder.parent.as_posix()))
    doc = Document(content="text", images=[_image("a.png"), image])
    with pytest.raises(ValueError, match="leads out of"):
        await doc.export_to_directory(folder / "out")
    with pytest.raises(ValueError, match="leads out of"):
        await doc.export_to_markdown_file(folder / "out/x.md", inline_images=False)
    assert not (folder / "out").exists()  # nothing half-written
    assert (folder.parent / "notes.txt").read_text() == "private"
