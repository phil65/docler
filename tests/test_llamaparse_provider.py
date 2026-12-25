"""LlamaParseConverter with the real SDK; only its API call is replaced."""

import pathlib
from typing import Any

import httpx2
import pytest

from docler.converters.llamaparse_provider import LlamaParseConverter, utils


llama_parse = pytest.importorskip("llama_parse")

XLSM = "application/vnd.ms-excel.sheet.macroEnabled.12"
EU = "https://api.cloud.eu.llamaindex.ai"


async def test_job_options_and_downloads(monkeypatch: pytest.MonkeyPatch):
    jobs: list[tuple[Any, str]] = []
    downloads: list[str] = []

    def get_json_result(parser: Any, path: str) -> list[dict[str, Any]]:
        jobs.append((parser, pathlib.Path(path).suffix))
        return [{"job_id": "1", "pages": [{"md": "text", "images": [{"name": "a.png"}]}]}]

    def download(request: httpx2.Request) -> httpx2.Response:
        downloads.append(str(request.url))
        return httpx2.Response(200, content=b"PNG")

    real_client = httpx2.Client
    transport = httpx2.MockTransport(download)
    monkeypatch.setattr(utils.httpx2, "Client", lambda **kw: real_client(transport=transport, **kw))
    monkeypatch.setattr(llama_parse.LlamaParse, "get_json_result", get_json_result)
    monkeypatch.setenv("LLAMA_CLOUD_BASE_URL", EU)

    converter = LlamaParseConverter(api_key="key", languages=["zh", "en"])
    document = await converter.convert_content(b"x", XLSM)
    assert "text" in document.content
    parser, extension = jobs[0]
    assert extension == ".xlsm"
    # The images are on the server that runs the job.
    assert downloads == [f"{EU}/api/parsing/job/1/result/image/a.png"]
    # Only the codes the SDK lists: "zh" isn't one.
    assert parser.language == "ch_sim"


@pytest.mark.parametrize(("languages", "code"), [(None, None), (["de", "en"], "de")])
def test_other_languages_are_sent_as_they_are(languages: Any, code: str | None):
    assert LlamaParseConverter(api_key="key", languages=languages).language == code
