"""UpstageConverter with a fake API, shaped like tests/responses/upstage-response.json."""

import base64
from typing import Any

import httpx2
import pytest

from docler.converters.upstage_provider.provider import UpstageConverter
from docler_config.converter_configs import UpstageConfig


PLACEHOLDER = "![image](/image/placeholder)"
TABLE = "| a | b |\n| --- | --- |\n| 1 | 2 |"


def _element(index: int, category: str, markdown: str, image: bytes | None) -> dict[str, Any]:
    element = {"id": index, "page": 1, "category": category, "content": {"markdown": markdown}}
    return element | ({"base64_encoding": base64.b64encode(image).decode()} if image else {})


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> list[httpx2.Request]:
    # Upstage sends image data for the requested categories only.
    images = {"table": b"TABLE", "chart": b"CHART", "figure": b"FIGURE"}
    texts = {"table": TABLE, "chart": f"{PLACEHOLDER}\n- bars", "figure": PLACEHOLDER}
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        body = request.read().decode(errors="replace")
        elements = [
            _element(i, name, texts[name], image if f"'{name}'" in body else None)
            for i, (name, image) in enumerate(images.items())
        ]
        content = {"markdown": "\n\n".join(texts.values())}
        return httpx2.Response(
            200, json={"content": content, "elements": elements, "usage": {"pages": 1}}
        )

    real_client = httpx2.Client
    transport = httpx2.MockTransport(handle)
    monkeypatch.setattr(httpx2, "Client", lambda **kw: real_client(transport=transport, **kw))
    return requests


@pytest.mark.parametrize(
    ("categories", "chart", "figure"),
    [
        (None, b"CHART", b"FIGURE"),
        ({"figure", "table"}, None, b"FIGURE"),
        ({"figure"}, None, b"FIGURE"),
        ({"chart"}, b"CHART", None),
    ],
)
@pytest.mark.usefixtures("requests")
async def test_images_replace_their_own_placeholder(
    categories: Any, chart: bytes | None, figure: bytes | None
):
    converter = UpstageConverter(api_key="k", base64_categories=categories)
    doc = await converter.convert_content(b"%PDF", "application/pdf")
    links = {f"![{i.id}]({i.filename})": i.content for i in doc.images}
    lines = doc.content.splitlines()
    assert links.get(lines[lines.index("- bars") - 1]) == chart
    assert links.get(lines[-1]) == figure
    assert (b"TABLE" in links.values()) == ("table" in (categories or ()))
    assert TABLE in doc.content


async def test_config_and_converter_use_the_same_url(requests: list[httpx2.Request]):
    for converter in (UpstageConverter(api_key="k"), UpstageConfig(api_key="k").get_provider()):  # ty: ignore[invalid-argument-type]
        await converter.convert_content(b"%PDF", "application/pdf")
    assert {str(r.url) for r in requests} == {"https://api.upstage.ai/v1/document-digitization"}


async def test_page_range_does_not_apply_to_images(requests: list[httpx2.Request]):
    converter = UpstageConverter(api_key="k", page_range="1-5")
    await converter.convert_content(b"an image", "image/png")
    assert b"an image" in requests[0].read()


@pytest.mark.parametrize(
    ("pages", "expected_pages"),
    [
        (
            {
                1: ["ACME Report", "body 1"],
                2: ["ACME Report", "body 2"],
                3: ["ACME Report", "body 3"],
            },
            ["ACME Report\n\nbody 1", "ACME Report\n\nbody 2", "ACME Report\n\nbody 3"],
        ),
        (
            {1: ["body 1", PLACEHOLDER, "rest of 1"], 2: [PLACEHOLDER, "body 2"]},
            [f"body 1\n\n{PLACEHOLDER}\n\nrest of 1", f"{PLACEHOLDER}\n\nbody 2"],
        ),
        (
            {1: ["The year at ACME", "more"], 2: ["The year", "body 2"]},
            ["The year at ACME\n\nmore", "The year\n\nbody 2"],
        ),
    ],
    ids=["running-header", "figure-placeholder", "substring-anchor"],
)
async def test_page_breaks_stay_after_previous_page_elements(
    pages: dict[int, list[str]],
    expected_pages: list[str],
    monkeypatch: pytest.MonkeyPatch,
):
    from docler.markdown.utils import split_markdown_by_page

    elements = [
        {"id": i, "page": page, "category": "paragraph", "content": {"markdown": md}}
        for i, (page, md) in enumerate((p, md) for p, mds in pages.items() for md in mds)
    ]
    body = {
        "content": {"markdown": "\n\n".join(e["content"]["markdown"] for e in elements)},
        "elements": elements,
        "usage": {"pages": len(pages)},
    }
    real_client = httpx2.Client
    transport = httpx2.MockTransport(lambda _: httpx2.Response(200, json=body))
    monkeypatch.setattr(httpx2, "Client", lambda **kw: real_client(transport=transport, **kw))

    doc = await UpstageConverter(api_key="k").convert_content(b"%PDF", "application/pdf")
    split_pages = [p.strip() for p in split_markdown_by_page(doc.content)[1:]]
    assert split_pages == expected_pages


async def test_office_upload_filename(requests: list[httpx2.Request]):
    await UpstageConverter(api_key="k").convert_content(b"office", "application/msword")
    assert b'filename="document.doc"' in requests[0].content
