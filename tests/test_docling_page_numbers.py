"""Tests for Docling per-page markdown export and page numbering."""

from io import BytesIO
from types import SimpleNamespace
from typing import Any

import pytest

from docler.converters.docling_provider.provider import export_docling_document
from docler.converters.docling_provider.utils import docling_page_number_map
from docler.markdown import PAGE_BREAK_TYPE, parse_metadata_comments, split_markdown_by_page


def _page_numbers(content: str) -> list[int]:
    return [meta["next_page"] for meta in parse_metadata_comments(content, PAGE_BREAK_TYPE)]


def _page_texts(content: str) -> list[str]:
    # Content starts with the first page-break marker, so element 0 before it is empty.
    parts = split_markdown_by_page(content)
    assert parts[0] == ""
    return [part.strip() for part in parts[1:]]


def _make_docling_document(
    page_texts: dict[int, str | None],
    *,
    picture_pages: list[int] | None = None,
) -> Any:
    pytest.importorskip("docling_core")
    from docling_core.types.doc.base import BoundingBox, Size
    from docling_core.types.doc.document import DoclingDocument, ImageRef, ProvenanceItem
    from docling_core.types.doc.labels import DocItemLabel

    doc = DoclingDocument(name="test")
    for page_no in page_texts:
        doc.add_page(page_no=page_no, size=Size(width=612, height=792))

    def _prov(page_no: int) -> ProvenanceItem:
        return ProvenanceItem(
            page_no=page_no,
            bbox=BoundingBox(l=0, t=0, r=100, b=100),
            charspan=(0, 10),
        )

    for page_no, text in page_texts.items():
        if text:
            doc.add_text(label=DocItemLabel.TEXT, text=text, prov=_prov(page_no))
        if picture_pages and page_no in picture_pages:
            pil_image_mod = pytest.importorskip("PIL.Image")
            pil_img = pil_image_mod.new("RGB", (8, 8), color="red")
            doc.add_picture(image=ImageRef.from_pil(pil_img, dpi=72), prov=_prov(page_no))

    return doc


def test_docling_blank_page_preserves_page_numbers():
    doc = _make_docling_document({
        1: "Page one text",
        2: None,
        3: "Page three text",
        4: "Page four text",
    })

    result = export_docling_document(doc)

    assert _page_numbers(result.content) == [1, 2, 3, 4]
    assert _page_texts(result.content) == [
        "Page one text",
        "",
        "Page three text",
        "Page four text",
    ]


def test_docling_contiguous_range_not_starting_at_one():
    doc = _make_docling_document({
        3: "Third page",
        4: None,
        5: "Fifth page",
    })

    page_map = docling_page_number_map("3-5")
    assert page_map is None
    result = export_docling_document(doc, page_map=page_map)

    assert _page_numbers(result.content) == [3, 4, 5]
    assert _page_texts(result.content) == ["Third page", "", "Fifth page"]


def test_docling_non_contiguous_page_mapping():
    doc = _make_docling_document({
        1: "Original page two",
        2: "Original page five",
    })

    page_map = docling_page_number_map("2,5")
    assert page_map == {1: 2, 2: 5}
    result = export_docling_document(doc, page_map=page_map)

    assert _page_numbers(result.content) == [2, 5]
    assert _page_texts(result.content) == ["Original page two", "Original page five"]


def test_docling_images_replaced_in_order_across_pages():
    doc = _make_docling_document(
        {1: "Page one", 2: None, 3: "Page three"},
        picture_pages=[1, 3],
    )

    result = export_docling_document(doc)

    assert _page_numbers(result.content) == [1, 2, 3]
    assert "<!-- image -->" not in result.content
    assert [img.id for img in result.images] == ["img-0", "img-1"]
    pages = _page_texts(result.content)
    assert "![img-0](img-0.png)" in pages[0]
    assert pages[1] == ""
    assert "![img-1](img-1.png)" in pages[2]


@pytest.mark.parametrize(
    ("page_range", "expected"),
    [
        (None, None),
        ("1-5", None),
        ("3-5", None),
        ("5", None),
        ("2,5", {1: 2, 2: 5}),
        ("5,2", {1: 2, 2: 5}),
        ("1-3,7", {1: 1, 2: 2, 3: 3, 4: 7}),
    ],
)
def test_docling_page_number_map(page_range: str | None, expected: dict[int, int] | None):
    assert docling_page_number_map(page_range) == expected


class _StubDoclingDocument:
    """Minimal stand-in for DoclingDocument so assembly runs without docling_core."""

    def __init__(
        self,
        pages: dict[int, str],
        pictures: list[Any] | None = None,
    ) -> None:
        self.pages = {p: object() for p in pages}
        self._page_md = pages
        self.pictures = pictures or []
        self.calls: list[dict[str, Any]] = []

    def export_to_markdown(self, **kwargs: Any) -> str:
        assert "page_break_placeholder" not in kwargs
        self.calls.append(kwargs)
        return self._page_md[kwargs["page_no"]]


def test_export_blank_page_and_images_without_docling_core(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "docler.converters.docling_provider.provider.pil_to_bytes",
        lambda img, **_: img.encode(),
    )
    pictures = [
        SimpleNamespace(image=SimpleNamespace(pil_image="pic-0")),
        SimpleNamespace(image=None),
        SimpleNamespace(image=SimpleNamespace(pil_image="pic-2")),
    ]
    doc = _StubDoclingDocument(
        {
            4: "Page four\n\n<!-- image -->",
            2: "",
            1: "Page one\n\n<!-- image -->",
            3: "Page three",
        },
        pictures=pictures,
    )

    result = export_docling_document(doc)  # type: ignore[arg-type]

    assert [call["page_no"] for call in doc.calls] == [1, 2, 3, 4]
    assert _page_numbers(result.content) == [1, 2, 3, 4]
    assert _page_texts(result.content) == [
        "Page one\n\n![img-0](img-0.png)",
        "",
        "Page three",
        "Page four\n\n![img-2](img-2.png)",
    ]
    assert [img.id for img in result.images] == ["img-0", "img-2"]
    assert [img.content for img in result.images] == [b"pic-0", b"pic-2"]


def test_export_docling_image_bytes_match_png_metadata():
    pil = pytest.importorskip("PIL.Image")
    image = pil.new("RGBA", (2, 2), (255, 0, 0, 128))
    pictures = [SimpleNamespace(image=SimpleNamespace(pil_image=image))]
    doc = _StubDoclingDocument({1: "Page one\n\n<!-- image -->"}, pictures=pictures)

    result = export_docling_document(doc)  # type: ignore[arg-type]

    assert result.images[0].filename == "img-0.png"
    assert result.images[0].mime_type == "image/png"
    with pil.open(BytesIO(result.images[0].content)) as decoded:
        assert decoded.format == "PNG"
        assert decoded.getpixel((0, 0)) == (255, 0, 0, 128)


def test_export_non_contiguous_mapping_without_docling_core():
    doc = _StubDoclingDocument({1: "Second page", 2: "Fifth page"})
    page_map = docling_page_number_map("2,5")

    result = export_docling_document(doc, page_map=page_map)  # type: ignore[arg-type]

    assert _page_numbers(result.content) == [2, 5]
    assert _page_texts(result.content) == ["Second page", "Fifth page"]
