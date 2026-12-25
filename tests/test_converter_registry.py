"""Which converters are listed and picked by default."""

import httpx2
import pytest

from docler import ConverterRegistry, DoclingRemoteConverter


@pytest.fixture(autouse=True)
def _no_endpoint(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("DOCLING_REMOTE_ENDPOINT", raising=False)
    monkeypatch.delenv("DOCLING_REMOTE_API_KEY", raising=False)


def test_docling_remote_is_listed_with_an_endpoint(monkeypatch: pytest.MonkeyPatch):
    # It needs no key: without an endpoint it would be picked with no server behind it.
    names = [c.NAME for c in ConverterRegistry.create_default()._converters]
    assert "docling_remote" not in names
    monkeypatch.setenv("DOCLING_REMOTE_ENDPOINT", "http://docling:5001/")
    monkeypatch.setenv("DOCLING_REMOTE_API_KEY", "key")
    converter = ConverterRegistry.create_default().get_converter_by_name("docling_remote")
    assert isinstance(converter, DoclingRemoteConverter)
    assert (converter.endpoint, converter.api_key) == ("http://docling:5001", "key")


async def test_api_lists_docling_remote(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("fastapi")
    from docler_api.main import create_app
    from docler_api.settings import ApiSettings

    monkeypatch.setenv("DOCLING_REMOTE_ENDPOINT", "http://docling:5001")
    transport = httpx2.ASGITransport(app=create_app(ApiSettings()))
    async with httpx2.AsyncClient(transport=transport, base_url="http://localhost") as client:
        response = await client.get("/v1/converters")
    assert "docling_remote" in {c["name"] for c in response.json()["converters"]}
