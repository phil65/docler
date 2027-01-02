"""LlamaParse response processing."""

from typing import Any

import httpx2
import pytest

from docler.converters.llamaparse_provider import utils


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> list[httpx2.Client]:
    def handle(request: httpx2.Request) -> httpx2.Response:
        assert request.headers["authorization"] == "Bearer key"
        assert request.url.host == "api.cloud.eu.llamaindex.ai"
        return httpx2.Response(200, content=request.url.path.encode())

    created: list[httpx2.Client] = []
    real_client = httpx2.Client

    def client(**kwargs: Any) -> httpx2.Client:
        created.append(real_client(transport=httpx2.MockTransport(handle), **kwargs))
        return created[-1]

    monkeypatch.setattr(utils.httpx2, "Client", client)
    return created


def test_markdown_links_use_renamed_image_filenames(clients: list[httpx2.Client]):
    result = [
        {
            "job_id": "j1",
            "pages": [
                {
                    "md": (
                        "# Sales\n\n[Revenue chart](page_1_chart_1.jpg)\n\n"
                        "![Revenue image](page_1_chart_1.jpg)\n\n"
                        "Original filename: page_1_chart_1.jpg"
                    ),
                    "images": [{"name": "page_1_chart_1.jpg"}],
                }
            ],
        }
    ]

    parts, images = utils.process_response(result, "key", "https://api.cloud.eu.llamaindex.ai")

    assert images[0].filename == "img-0.jpg"
    assert "[Revenue chart](img-0.jpg)" in parts[-1]
    assert "![Revenue image](img-0.jpg)" in parts[-1]
    assert "Original filename: page_1_chart_1.jpg" in parts[-1]


def test_images_are_fetched_over_one_client(clients: list[httpx2.Client]):
    images = [{"name": f"img_{i}.jpg"} for i in range(3)]
    result = [{"job_id": "j1", "pages": [{"md": "# One", "images": images}, {"md": "two"}]}]
    parts, found = utils.process_response(result, "key", "https://api.cloud.eu.llamaindex.ai")
    assert len(clients) == 1
    assert [i.filename for i in found] == ["img-0.jpg", "img-1.jpg", "img-2.jpg"]
    assert found[0].mime_type == "image/jpeg"
    assert found[0].content == b"/api/parsing/job/j1/result/image/img_0.jpg"
    assert "# One" in parts
    assert "two" in parts


def test_svg_mime_type(clients: list[httpx2.Client]):
    result = [{"job_id": "j1", "pages": [{"images": [{"name": "chart.svg"}]}]}]
    _, images = utils.process_response(result, "key", "https://api.cloud.eu.llamaindex.ai")
    assert images[0].mime_type == "image/svg+xml"


def test_page_breaks_use_response_page_numbers(clients: list[httpx2.Client]):
    result = [
        {
            "job_id": "j1",
            "pages": [
                {"page": 5, "md": "five"},
                {"page": 6, "md": "six"},
                {"page": 9, "md": "nine"},
            ],
        }
    ]
    parts, _ = utils.process_response(result, "key", "https://api.cloud.eu.llamaindex.ai")
    assert [p for p in parts if "next_page" in p] == [
        utils.create_page_break(next_page=5),
        utils.create_page_break(next_page=6),
        utils.create_page_break(next_page=9),
    ]
