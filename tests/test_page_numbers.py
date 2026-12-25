"""Page order and page numbers of conversions with a page range (fake services)."""

import io
import re
from types import SimpleNamespace
from typing import Any

import httpx2
from pypdf import PdfReader, PdfWriter
import pytest

from docler.converters.azure_provider import AzureConverter
from docler.converters.azure_provider.utils import replace_page_breaks
from docler.converters.marker_provider.provider import MarkerConverter
from docler.converters.upstage_provider import UpstageConverter
from docler.pdf_utils import extract_pdf_pages


def _pdf(pages: int = 40) -> bytes:
    """A PDF whose page n is 100 + n wide."""
    writer = PdfWriter()
    for i in range(1, pages + 1):
        writer.add_blank_page(width=100 + i, height=100)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _page_numbers(pdf: bytes) -> list[int]:
    return [int(page.mediabox.width) - 100 for page in PdfReader(io.BytesIO(pdf)).pages]


def _markers(content: str) -> list[int]:
    return [int(n) for n in re.findall(r'"next_page":(\d+)', content)]


@pytest.mark.parametrize(
    ("page_range", "expected"),
    [
        ("8-10", [8, 9, 10]),
        ("30-35", [30, 31, 32, 33, 34, 35]),
        ("2,9", [2, 9]),
        ("33,1,20", [1, 20, 33]),
        ("39-50", [39, 40]),
    ],
)
def test_pages_are_extracted_in_document_order(page_range: str, expected: list[int]):
    assert _page_numbers(extract_pdf_pages(_pdf(), page_range)) == expected


def test_marker_gets_a_list_of_pages():
    assert MarkerConverter(page_range="8-10,2").config["page_range"] == [1, 7, 8, 9]
    assert "page_range" not in MarkerConverter().config


@pytest.mark.parametrize(
    ("page_range", "expected"), [("8-10", [8, 9, 10]), ("9,2,4", [2, 4, 9]), (None, [1, 2, 3])]
)
def test_upstage_numbers_the_pages_of_the_document(
    page_range: str | None, expected: list[int], monkeypatch: pytest.MonkeyPatch
):
    elements = [
        {"id": i, "page": i + 1, "category": "paragraph", "content": {"markdown": f"text {i}"}}
        for i in range(3)
    ]
    body = {
        "content": {"markdown": "text 0\n\ntext 1\n\ntext 2"},
        "elements": elements,
        "usage": {"pages": 3},
    }
    transport = httpx2.MockTransport(lambda _: httpx2.Response(200, json=body))
    real_client = httpx2.Client
    monkeypatch.setattr(httpx2, "Client", lambda **kw: real_client(transport=transport, **kw))
    converter = UpstageConverter(api_key="k", page_range=page_range)
    result = converter._convert_sync(io.BytesIO(_pdf()), "application/pdf")
    assert _markers(result.content) == expected


def test_azure_numbers_the_pages_of_the_document():
    from azure.ai.documentintelligence.models import AnalyzeResult

    pages = [{"pageNumber": 5}, {"pageNumber": 6}, {"pageNumber": 9}]
    content = "five\n<!-- PageBreak -->\nsix\n<!-- PageBreak -->\nnine"
    result = AnalyzeResult({"modelId": "m", "content": content, "pages": pages})

    def analyze(**_: Any) -> Any:
        return SimpleNamespace(details={"operation_id": "o"}, result=lambda: result)

    converter = AzureConverter(endpoint="https://x.invalid", api_key="k", page_range="5-6,9")
    converter._client = SimpleNamespace(begin_analyze_document=analyze)
    converted = converter._convert_sync(io.BytesIO(b"x"), "application/pdf")
    assert _markers(converted.content) == [5, 6, 9]


def test_azure_page_breaks_without_page_numbers():
    content = "a<!-- PageBreak -->b<!-- PageBreak -->c"
    assert _markers(replace_page_breaks(content)) == [1, 2, 3]
    assert _markers(replace_page_breaks(content, [4])) == [4, 5, 6]
