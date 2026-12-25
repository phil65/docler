"""MarkItDown converter tests with a fake markitdown module (it needs Python < 3.14)."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import sys
import types
from typing import Any, ClassVar

import pytest

from docler.converters.markitdown_provider import MarkItDownConverter


@dataclass
class FakeStreamInfo:
    mimetype: str | None = None
    extension: str | None = None


@dataclass
class FakeResult:
    text_content: str
    title: str | None = None


class FakeMarkItDown:
    calls: ClassVar[list[dict[str, Any]]] = []
    result: ClassVar[FakeResult | None] = FakeResult("# Hello")

    def convert(self, source: Any, **kwargs: Any) -> FakeResult | None:
        FakeMarkItDown.calls.append(kwargs)
        return FakeMarkItDown.result


@pytest.fixture
def fake_markitdown(monkeypatch: pytest.MonkeyPatch) -> type[FakeMarkItDown]:
    module = types.ModuleType("markitdown")
    module.MarkItDown = FakeMarkItDown  # type: ignore[attr-defined]
    module.StreamInfo = FakeStreamInfo  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "markitdown", module)
    FakeMarkItDown.calls = []
    FakeMarkItDown.result = FakeResult("# Hello")
    return FakeMarkItDown


def test_passes_mime_type_and_extension(fake_markitdown: type[FakeMarkItDown]):
    converter = MarkItDownConverter()
    result = converter._convert_sync(BytesIO(b"# Hello"), "text/markdown")
    assert result.content == "# Hello"
    info = fake_markitdown.calls[0]["stream_info"]
    assert info == FakeStreamInfo(mimetype="text/markdown", extension=".md")


def test_no_result_is_a_clear_error(fake_markitdown: type[FakeMarkItDown]):
    """Old markitdown (< 0.1) returns None for streams (seen as "'NoneType' ... text_content")."""
    fake_markitdown.result = None
    converter = MarkItDownConverter()
    with pytest.raises(ValueError, match=r"markitdown returned no result"):
        converter._convert_sync(BytesIO(b"# Hello"), "text/markdown")


def test_embedded_images_are_moved_out_of_the_text(fake_markitdown: type[FakeMarkItDown]):
    png = "data:image/png;base64,UE5H"
    text = f"a\n\n![]({png})\n\n![A cat]({png}) ![x](data:image/svg+xml;base64,U1ZH)\n\n![y](z.png)"
    fake_markitdown.result = FakeResult(text)
    result = MarkItDownConverter()._convert_sync(BytesIO(b"x"), "text/html")
    links = "a\n\n![img-0](img-0.png)\n\n![img-1](img-1.png) ![img-2](img-2.svg)\n\n![y](z.png)"
    assert result.content == links
    assert [image.content for image in result.images] == [b"PNG", b"PNG", b"SVG"]
    assert [image.description for image in result.images] == [None, "A cat", "x"]


def test_embedded_images_with_brackets_title_or_parameters(
    fake_markitdown: type[FakeMarkItDown],
):
    text = (
        '![Fig. [1]](data:image/png;base64,UE5H "A title") '
        "![](DATA:IMAGE/SVG+XML;charset=utf-8;BASE64,U1ZH)"
    )
    fake_markitdown.result = FakeResult(text)
    result = MarkItDownConverter()._convert_sync(BytesIO(b"x"), "text/html")
    assert result.content == "![img-0](img-0.png) ![img-1](img-1.svg)"
    assert [image.description for image in result.images] == ["Fig. [1]", None]


def test_broken_embedded_images_stay_in_the_text(fake_markitdown: type[FakeMarkItDown]):
    text = "![x](data:image/png;base64,UE5HX)"
    fake_markitdown.result = FakeResult(text)
    result = MarkItDownConverter()._convert_sync(BytesIO(b"x"), "text/html")
    assert (result.content, result.images) == (text, [])


async def test_images_are_refused(fake_markitdown: type[FakeMarkItDown]):
    # markitdown has no OCR: they gave an empty document.
    with pytest.raises(ValueError, match="Unsupported MIME type"):
        await MarkItDownConverter().convert_content(b"PNG", "image/png")


RESOURCES = Path(__file__).parents[1] / "src/docler/resources"


@pytest.mark.parametrize("name", ["test.docx", "test.pptx", "test.xlsx", "test.xls"])
async def test_real_markitdown_converts_office_files(name: str):
    pytest.importorskip("markitdown", minversion="0.1")
    document = await MarkItDownConverter().convert_file(RESOURCES / name)
    assert document.content.strip()
    assert "base64" not in document.content


def test_real_markitdown_has_a_converter_for_each_type():
    markitdown = pytest.importorskip("markitdown", minversion="0.1")
    from docler.converters.base import _get_extension_for_mime

    converters = [r.converter for r in markitdown.MarkItDown()._converters]
    for mime_type in MarkItDownConverter.SUPPORTED_MIME_TYPES:
        info = markitdown.StreamInfo(
            mimetype=mime_type, extension=_get_extension_for_mime(mime_type)
        )
        assert any(converter.accepts(BytesIO(), info) for converter in converters), mime_type
