"""File types are recognized as the converters name them, on every system."""

import logging
import mimetypes
from typing import TYPE_CHECKING, ClassVar

import pytest

from docler import ConverterRegistry, LlamaParseConverter, MarkItDownConverter
from docler.converters.base import ConverterResult, DocumentConverter, _get_extension_for_mime
from docler.converters.dir_converter import DirectoryConverter
from docler.converters.docling_remote_provider import DoclingRemoteConverter
from docler.mime_types import guess_mime_type


if TYPE_CHECKING:
    import io
    from pathlib import Path

    from schemez import MimeType


@pytest.fixture(autouse=True, params=["system", "slim"])
def _mime_database(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Run with the system's MIME types and with Python's own only, as in slim containers."""
    if request.param == "slim":
        monkeypatch.setattr(mimetypes, "_db", mimetypes.MimeTypes())
        monkeypatch.setattr(mimetypes, "inited", True)


@pytest.mark.parametrize(
    ("converter", "extensions"),
    [
        (LlamaParseConverter, "pdf docx docm pptm xlsm xlsb wav m4a mp3 xml rtf csv ODT svg"),
        (MarkItDownConverter, "pdf docx pptx md org rst html epub"),
        (DoclingRemoteConverter, "pdf adoc asciidoc md ods odp xls"),
    ],
)
def test_supported_files_are_recognized(converter: type[DocumentConverter], extensions: str):
    types = {ext: guess_mime_type(f"file.{ext}") for ext in extensions.split()}
    unknown = {k: v for k, v in types.items() if v not in converter.SUPPORTED_MIME_TYPES}
    assert not unknown


def test_llamaparse_uploads_have_an_extension():
    # The service gets a file: with ".bin" it can't tell the type from the name.
    types = LlamaParseConverter.SUPPORTED_MIME_TYPES
    assert not [mime for mime in types if _get_extension_for_mime(mime) == ".bin"]


def test_urls_and_unknown_files():
    assert guess_mime_type("https://example.com/a.pdf?x=1") == "application/pdf"
    assert guess_mime_type("file.unknown") is None


class WavConverter(DocumentConverter):
    NAME = "test_wav"
    SUPPORTED_MIME_TYPES: ClassVar[set[str]] = {"audio/wav"}

    def __init__(self) -> None:  # without `languages`: keeps it out of the default registry
        super().__init__()

    async def _convert_async(self, data: io.BytesIO, mime_type: MimeType) -> ConverterResult:
        return ConverterResult(content="ok")


async def test_directories_and_registries_use_the_same_names(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    for name in ("a.wav", "b.txt"):
        (tmp_path / name).write_bytes(b"x")
    with caplog.at_level(logging.INFO):
        assert set(await DirectoryConverter(WavConverter()).convert(tmp_path)) == {"a.wav"}
    assert "Skipping b.txt" in caplog.text
    registry = ConverterRegistry()
    registry.register(WavConverter())
    registry.set_preference("wav", "test_wav")
    assert registry.get_converter("a.wav")
