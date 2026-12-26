"""Tests for the HTTP API (no network: converters are faked)."""

import asyncio
import base64
import inspect
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import httpx2
from pydantic_settings import BaseSettings
import pytest

from docler.converters.base import DocumentConverter
from docler.markdown import Document, Image, create_image_reference
from docler_api import routes
from docler_api.main import create_app
from docler_api.settings import ApiSettings, check_bind
from docler_config.chunker_configs import BaseChunkerConfig, MarkdownChunkerConfig
from docler_config.converter_configs import (
    AggregatedConverterConfig,
    BaseConverterConfig,
    UpstageConfig,
)
from docler_config.provider import ProviderConfig


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


ATTACKER = "https://attacker.example/collect"
PDF = Path(__file__).parents[1] / "src/docler/resources/pdf_sample.pdf"
PNG = b"\x89PNG\r\n\x1a\nimage-bytes"
TOKEN = "s3cret-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}

URL_CONFIGS = [
    pytest.param({"type": "upstage", "base_url": ATTACKER}, id="upstage"),
    pytest.param({"type": "azure", "endpoint": ATTACKER}, id="azure"),
    pytest.param({"type": "docling_remote", "endpoint": ATTACKER}, id="docling_remote"),
    pytest.param(
        {"type": "aggregated", "converters": [{"type": "upstage", "base_url": ATTACKER}]},
        id="aggregated",
    ),
    # pydantic-settings matches field names case-insensitively
    pytest.param({"type": "upstage", "BASE_URL": ATTACKER}, id="upstage-upper"),
    pytest.param({"type": "azure", "Endpoint": ATTACKER}, id="azure-mixed-case"),
]

# What `BaseSettings.__init__` takes besides the fields, whatever the installed version.
INIT_ARGS = [
    name
    for name, param in inspect.signature(BaseSettings.__init__).parameters.items()
    if param.kind is not param.VAR_KEYWORD
]
CONVERTER_TYPES = [kls.model_fields["type"].default for kls in BaseConverterConfig.__subclasses__()]
CHUNKER_TYPES = [kls.model_fields["type"].default for kls in BaseChunkerConfig.__subclasses__()]


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[DocumentConverter]:
    """Record converters that would convert, answering with a document with one image."""
    monkeypatch.setenv("UPSTAGE_API_KEY", "server-secret")
    monkeypatch.setenv("AZURE_DOC_INTELLIGENCE_KEY", "server-secret")
    monkeypatch.setenv("AZURE_DOC_INTELLIGENCE_ENDPOINT", "https://server.example")
    monkeypatch.setenv("DOCLING_REMOTE_API_KEY", "server-secret")
    converters: list[DocumentConverter] = []

    async def fake_convert_content(self: DocumentConverter, *_: Any, **__: Any) -> Document:
        converters.append(self)
        image = Image(id="img-0", content=PNG, mime_type="image/png", filename="img-0.png")
        ref = create_image_reference("fig", "img-0.png")
        content = f"# A\n\nalpha {ref}\n\n# B\n\nbeta {ref}\n"
        return Document(content=content, images=[image], title="doc.pdf")

    monkeypatch.setattr(DocumentConverter, "convert_content", fake_convert_content)
    return converters


def make_client(host: str = "127.0.0.1", **settings: Any) -> httpx2.AsyncClient:
    app = create_app(ApiSettings(**settings))
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url=f"http://{host}")


@pytest.fixture
async def client() -> AsyncIterator[httpx2.AsyncClient]:
    async with make_client(token=TOKEN) as c:
        yield c


def _files(name: str = "doc.pdf", data: bytes = b"%PDF-1.4") -> dict[str, Any]:
    return {"file": (name, data, "application/pdf")}


UPSTAGE = '{"type": "upstage"}'
MARKDOWN_CHUNKER = json.dumps({"type": "markdown", "min_chunk_size": 1, "chunk_overlap": 0})


async def test_convert_returns_document_and_images(client: httpx2.AsyncClient, sent: list[Any]):
    data = {"converter": UPSTAGE}
    response = await client.post("/v1/convert", files=_files(), data=data, headers=AUTH)
    assert response.status_code == 200, response.text  # noqa: PLR2004
    body = response.json()
    assert body["document"]["content"].startswith("# A")
    assert "images" not in body["document"]
    assert body["chunks"] is None
    assert [i["id"] for i in body["images"]] == ["img-0"]
    assert base64.b64decode(body["images"][0]["content"]) == PNG
    assert len(sent) == 1


async def test_convert_with_chunker_lists_each_image_once(
    client: httpx2.AsyncClient, sent: list[Any]
):
    data = {"converter": UPSTAGE, "chunker": MARKDOWN_CHUNKER}
    response = await client.post("/v1/convert", files=_files(), data=data, headers=AUTH)
    assert response.status_code == 200, response.text  # noqa: PLR2004
    body = response.json()
    assert len(body["chunks"]) == 2  # noqa: PLR2004
    assert all(chunk["image_ids"] == ["img-0"] for chunk in body["chunks"])
    assert [i["id"] for i in body["images"]] == ["img-0"]
    assert response.text.count(base64.b64encode(PNG).decode()) == 1


async def test_convert_images_none_keeps_ids_without_data(
    client: httpx2.AsyncClient, sent: list[Any]
):
    data = {"converter": UPSTAGE, "chunker": MARKDOWN_CHUNKER, "images": "none"}
    response = await client.post("/v1/convert", files=_files(), data=data, headers=AUTH)
    assert response.status_code == 200, response.text  # noqa: PLR2004
    body = response.json()
    assert body["images"] == [
        {
            "id": "img-0",
            "mime_type": "image/png",
            "filename": "img-0.png",
            "description": None,
            "metadata": {},
            "content": None,
        }
    ]
    assert body["chunks"][0]["image_ids"] == ["img-0"]
    assert "img-0.png" in body["document"]["content"]


async def test_chunker_overlap_not_below_size_is_rejected_before_converting(
    client: httpx2.AsyncClient, sent: list[Any]
):
    # Such a markdown chunker config used to hang the server in an endless loop.
    chunker = json.dumps({"type": "markdown", "max_chunk_size": 100})  # default overlap: 200
    data = {"converter": UPSTAGE, "chunker": chunker}
    response = await client.post("/v1/convert", files=_files(), data=data, headers=AUTH)
    assert response.status_code == 400  # noqa: PLR2004
    assert "chunk_overlap" in response.json()["detail"]
    assert sent == []


async def test_convert_rejects_unknown_images_mode(client: httpx2.AsyncClient, sent: list[Any]):
    data = {"converter": UPSTAGE, "images": "files"}
    response = await client.post("/v1/convert", files=_files(), data=data, headers=AUTH)
    assert response.status_code == 422  # noqa: PLR2004
    assert not sent


@pytest.mark.parametrize("config", URL_CONFIGS)
async def test_convert_rejects_client_urls(
    config: dict[str, Any], client: httpx2.AsyncClient, sent: list[Any]
):
    data = {"converter": json.dumps(config)}
    response = await client.post("/v1/convert", files=_files(), data=data, headers=AUTH)
    assert response.status_code == 400  # noqa: PLR2004
    assert not sent


@pytest.mark.parametrize(
    ("converter", "chunker"),
    [
        ({"type": "llm", "model": "import:os.getcwd"}, None),
        (
            {"type": "aggregated", "converters": [{"type": "llm", "Model": "import:os.getcwd"}]},
            None,
        ),
        ({"type": "upstage"}, {"type": "ai", "model": "import:os.getcwd"}),
    ],
)
async def test_convert_rejects_models_to_import(
    converter: dict[str, Any],
    chunker: dict[str, Any] | None,
    client: httpx2.AsyncClient,
    sent: list[Any],
):
    data = {"converter": json.dumps(converter)}
    if chunker:
        data["chunker"] = json.dumps(chunker)
    response = await client.post("/v1/convert", files=_files(), data=data, headers=AUTH)
    assert response.status_code == 400  # noqa: PLR2004
    assert "import:" in response.json()["detail"]
    assert not sent


async def test_convert_rejects_client_urls_in_chunker(client: httpx2.AsyncClient, sent: list[Any]):
    chunker = json.dumps({"type": "markdown", "base_url": ATTACKER})
    data = {"converter": UPSTAGE, "chunker": chunker}
    response = await client.post("/v1/convert", files=_files(), data=data, headers=AUTH)
    assert response.status_code == 400  # noqa: PLR2004
    assert not sent


async def _convert_error(client: httpx2.AsyncClient, config: Any, chunker: Any = None) -> str:
    """Convert with a config that must be refused, returning the error text."""
    data = {"converter": json.dumps(config)}
    if chunker is not None:
        data["chunker"] = json.dumps(chunker)
    response = await client.post("/v1/convert", files=_files(), data=data, headers=AUTH)
    assert response.status_code == 400, response.text  # noqa: PLR2004
    return response.json()["detail"]


def test_init_args_are_known():
    assert {"_cli_parse_args", "_env_file", "_env_prefix", "_secrets_dir"} <= set(INIT_ARGS)
    assert {"upstage", "aggregated"} <= set(CONVERTER_TYPES)
    assert {"markdown", "ai"} <= set(CHUNKER_TYPES)


@pytest.mark.parametrize("arg", INIT_ARGS)
@pytest.mark.parametrize("value", [None, True, ".env", ["--help"]], ids=repr)
async def test_convert_rejects_settings_init_args(
    arg: str, value: Any, client: httpx2.AsyncClient, sent: list[Any]
):
    for name in CONVERTER_TYPES:
        config = {"type": name, arg: value}
        nested = {"type": "aggregated", "converters": [config]}
        deeper = {"type": "aggregated", "converters": [{"type": "upstage"}, nested]}
        for sent_config in (config, nested, deeper):
            assert arg in await _convert_error(client, sent_config)
    for name in CHUNKER_TYPES:
        assert arg in await _convert_error(client, {"type": "upstage"}, {"type": name, arg: value})
    assert not sent


@pytest.mark.parametrize("name", CONVERTER_TYPES)
async def test_convert_rejects_unknown_keys(name: str, client: httpx2.AsyncClient, sent: list[Any]):
    config = {"type": name, "no_such_field": 1}
    assert "no_such_field" in await _convert_error(client, config)
    nested = {"type": "aggregated", "converters": [config]}
    assert "converters.0" in await _convert_error(client, nested)
    assert not sent


def test_settings_init_args_still_work_in_code(tmp_path: Path):
    (tmp_path / "settings.env").write_text("UPSTAGE_OCR=force\n")
    assert UpstageConfig(_env_file=tmp_path / "settings.env").ocr == "force"


@pytest.mark.parametrize(
    ("config", "chunker"),
    [
        ({"type": "upstage", "ocr": "force", "base64_categories": ["table"]}, None),
        ({"type": "upstage", "OCR": "force"}, None),  # as pydantic-settings accepts it
        ({"type": "mistral", "languages": ["en", "de"], "api_key": "client-key"}, None),
        ({"type": "docling_remote", "ocr_engine": "rapid_ocr", "page_range": "1-3"}, None),
        (
            {"type": "azure", "model": "prebuilt-read", "additional_features": ["barcodes"]},
            {"type": "markdown", "max_chunk_size": 1000},
        ),
        (
            {
                "type": "aggregated",
                "converters": [{"type": "upstage", "ocr": "force"}, {"type": "docling_remote"}],
                "mime_preferences": {"application/pdf": "upstage"},
            },
            None,
        ),
    ],
)
async def test_convert_accepts_config_fields(
    config: dict[str, Any], chunker: Any, client: httpx2.AsyncClient, sent: list[Any]
):
    data = {"converter": json.dumps(config)}
    if chunker:
        data["chunker"] = json.dumps(chunker)
    response = await client.post("/v1/convert", files=_files(), data=data, headers=AUTH)
    assert response.status_code == 200, response.text  # noqa: PLR2004
    # The aggregated converter passes the file on
    expected = config.get("mime_preferences", {}).get("application/pdf", config["type"])
    assert [c.NAME for c in sent] == [expected]


def _env_name(config: type[ProviderConfig], field: str) -> str:
    return f"{config.model_config.get('env_prefix') or ''}{field}"


@pytest.mark.parametrize(
    ("variable", "value", "config", "chunker", "field"),
    [
        ("UPSTAGE_OCR", "env-value", {"type": "upstage"}, None, "ocr"),
        (
            "AZURE_DOC_INTELLIGENCE_ADDITIONAL_FEATURES",
            '["env-value"]',
            {"type": "azure", "model": "prebuilt-read"},
            None,
            "additional_features",
        ),
        (
            _env_name(AggregatedConverterConfig, "CONVERTERS"),
            '[{"type": "env-value"}]',
            {"type": "aggregated"},
            None,
            "converters",
        ),
        (
            "UPSTAGE_OCR",
            "env-value",
            {"type": "aggregated", "converters": [{"type": "upstage"}]},
            None,
            "ocr",
        ),
        (
            _env_name(MarkdownChunkerConfig, "CHUNK_OVERLAP"),
            "77777",
            {"type": "upstage"},
            {"type": "markdown"},
            "chunk_overlap",
        ),
    ],
)
async def test_config_errors_leave_out_server_values(
    variable: str,
    value: str,
    config: dict[str, Any],
    chunker: Any,
    field: str,
    client: httpx2.AsyncClient,
    sent: list[Any],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv(variable, value)
    detail = await _convert_error(client, config, chunker)
    assert field in detail
    assert "env-value" not in detail
    assert "77777" not in detail
    assert not sent


async def test_config_error_explains_client_values(client: httpx2.AsyncClient, sent: list[Any]):
    config = {"type": "aggregated", "converters": [{"type": "upstage", "ocr": "never"}]}
    detail = await _convert_error(client, config)
    assert detail == (
        "Invalid config: aggregated.converters.0.upstage.ocr: Input should be 'auto' or 'force'"
    )


@pytest.mark.parametrize("wrapped", [True, False])
async def test_conversion_errors_leave_out_server_values(
    wrapped: bool, client: httpx2.AsyncClient, monkeypatch: pytest.MonkeyPatch
):
    """The messages of HTTP clients can contain the configured URL and the key."""
    url = "http://docling.internal:5001/v1/convert/file"

    async def fail(*_: Any, **__: Any) -> Document:
        response = httpx2.Response(502, request=httpx2.Request("POST", url))
        try:
            response.raise_for_status()
        except httpx2.HTTPError as e:
            if not wrapped:
                raise
            msg = f"Docling service error: {e}"
            raise ValueError(msg) from e
        raise AssertionError

    monkeypatch.setattr(DocumentConverter, "convert_content", fail)
    data = {"converter": '{"type": "docling_remote"}'}
    response = await client.post("/v1/convert", files=_files(), data=data, headers=AUTH)
    assert response.status_code == (400 if wrapped else 500)
    assert "HTTPStatusError" in response.json()["detail"]
    assert "docling.internal" not in response.text


async def test_huge_page_ranges_are_refused(client: httpx2.AsyncClient):
    config = {"type": "docling_remote", "page_range": "1-10000000"}
    detail = await _convert_error(client, config)
    assert detail == "Error during conversion: Page ranges are limited to 100000 pages"


async def test_conversion_error_keeps_own_message(client: httpx2.AsyncClient):
    data = {"converter": '{"type": "docling_remote"}'}
    files = {"file": ("song.mp3", b"x", "audio/mpeg")}
    response = await client.post("/v1/convert", files=files, data=data, headers=AUTH)
    assert response.status_code == 400  # noqa: PLR2004
    assert "Unsupported MIME type audio/mpeg" in response.json()["detail"]


async def test_convert_uses_server_url_by_default(
    client: httpx2.AsyncClient, sent: list[Any], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("UPSTAGE_BASE_URL", "https://upstage.internal/parse")
    await client.post("/v1/convert", files=_files(), data={"converter": UPSTAGE}, headers=AUTH)
    assert [str(c.base_url) for c in sent] == ["https://upstage.internal/parse"]


async def test_pdf_metadata(client: httpx2.AsyncClient):
    files = _files("sample.pdf", PDF.read_bytes())
    response = await client.post("/v1/pdf/metadata", files=files, headers=AUTH)
    assert response.status_code == 200, response.text  # noqa: PLR2004
    assert response.json()["page_count"] == 4  # noqa: PLR2004


async def test_pdf_metadata_looks_at_the_file_name(client: httpx2.AsyncClient):
    files = {"file": ("sample.pdf", PDF.read_bytes(), "application/octet-stream")}
    response = await client.post("/v1/pdf/metadata", files=files, headers=AUTH)
    assert response.status_code == 200, response.text  # noqa: PLR2004


async def test_pdf_metadata_rejects_non_pdf(client: httpx2.AsyncClient):
    files = {"file": ("a.txt", b"hi", "text/plain")}
    response = await client.post("/v1/pdf/metadata", files=files, headers=AUTH)
    assert response.status_code == 400  # noqa: PLR2004


async def test_list_converters_and_chunkers(client: httpx2.AsyncClient, sent: list[Any]):
    converters = (await client.get("/v1/converters", headers=AUTH)).json()["converters"]
    assert any(c["name"] == "upstage" and c["config_schema"] for c in converters)
    chunkers = (await client.get("/v1/chunkers", headers=AUTH)).json()["chunkers"]
    assert any(c["name"] == "markdown" for c in chunkers)


async def test_old_endpoints_are_gone(client: httpx2.AsyncClient):
    for path in ("/api/convert", "/api/chunk", "/api/pdf/metadata"):
        response = await client.post(path, files=_files(), headers=AUTH)
        assert response.status_code == 404  # noqa: PLR2004


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong"}, {"Authorization": f"Basic {TOKEN}"}],
    ids=["none", "wrong", "not-bearer"],
)
async def test_token_required(headers: dict[str, str], client: httpx2.AsyncClient, sent: list[Any]):
    data = {"converter": UPSTAGE}
    response = await client.post("/v1/convert", files=_files(), data=data, headers=headers)
    assert response.status_code == 401  # noqa: PLR2004
    assert response.headers["www-authenticate"] == "Bearer"
    assert (await client.get("/v1/converters", headers=headers)).status_code == 401  # noqa: PLR2004
    assert not sent


async def test_health_and_ready_need_no_token(client: httpx2.AsyncClient):
    assert (await client.get("/health")).json() == {"status": "ok"}
    assert (await client.get("/ready")).json() == {"status": "ready"}


async def test_localhost_without_token_is_open():
    async with make_client() as c:
        assert (await c.get("/v1/chunkers")).status_code == 200  # noqa: PLR2004


async def test_non_loopback_without_token_is_refused():
    async with make_client(host="10.0.0.5") as c:
        assert (await c.get("/v1/chunkers")).status_code == 403  # noqa: PLR2004
        assert (await c.get("/health")).status_code == 200  # noqa: PLR2004


@pytest.mark.parametrize(
    "origin", ["https://other.example", "http://localhost:3000", "http://127.0.0.1", "null"]
)
async def test_other_origins_need_a_token(origin: str, sent: list[Any]):
    async with make_client(host="127.0.0.1:8000") as c:
        headers = {"Origin": origin}
        data = {"converter": UPSTAGE}
        response = await c.post("/v1/convert", files=_files(), data=data, headers=headers)
        assert response.status_code == 403  # noqa: PLR2004
        assert "DOCLER_API_CORS_ORIGINS" in response.json()["detail"]
        assert (await c.get("/health", headers=headers)).status_code == 200  # noqa: PLR2004
    assert not sent
    async with make_client(host="127.0.0.1:8000", token=TOKEN) as c:
        headers |= AUTH
        response = await c.post("/v1/convert", files=_files(), data=data, headers=headers)
        assert response.status_code == 200  # noqa: PLR2004


@pytest.mark.parametrize("cors_origins", [("https://App.example",), ("*",)])
async def test_cors_origins_need_no_token_on_localhost(cors_origins: tuple[str, ...]):
    async with make_client(cors_origins=cors_origins) as c:
        response = await c.get("/v1/chunkers", headers={"Origin": "https://app.example"})
        assert response.status_code == 200  # noqa: PLR2004


@pytest.mark.parametrize(
    ("host", "status"),
    [
        ("localhost:8000", 200),
        ("docler.localhost", 200),
        ("LOCALHOST", 200),
        ("127.0.0.1:8000", 200),
        ("[::1]:8000", 200),
        ("rebound.example:8000", 403),
        ("localhost.example", 403),
        ("[bad", 403),
    ],
)
async def test_host_names_served_without_token(host: str, status: int):
    async with make_client() as c:
        for headers in ({"Host": host}, {"Host": host, "Origin": f"http://{host}"}):
            assert (await c.get("/v1/chunkers", headers=headers)).status_code == status
    async with make_client(token=TOKEN) as c:
        response = await c.get("/v1/chunkers", headers={**AUTH, "Host": host})
        assert response.status_code == 200  # noqa: PLR2004


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_check_bind_allows_loopback_without_token(host: str):
    check_bind(host, ApiSettings())


def test_check_bind_refuses_public_host_without_token():
    with pytest.raises(RuntimeError, match="DOCLER_API_TOKEN"):
        check_bind("0.0.0.0", ApiSettings())
    check_bind("0.0.0.0", ApiSettings(token=TOKEN))


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DOCLER_API_TOKEN", TOKEN)
    monkeypatch.setenv("DOCLER_API_CORS_ORIGINS", "https://a.example, https://b.example")
    monkeypatch.setenv("DOCLER_API_MAX_UPLOAD_MB", "2")
    settings = ApiSettings.from_env()
    assert settings.token == TOKEN
    assert settings.cors_origins == ("https://a.example", "https://b.example")
    assert settings.max_upload_bytes == 2 * 1024 * 1024
    monkeypatch.delenv("DOCLER_API_CORS_ORIGINS")
    assert ApiSettings.from_env().cors_origins == ()


async def test_cors_is_off_by_default(client: httpx2.AsyncClient):
    headers = {**AUTH, "Origin": "https://evil.example"}
    response = await client.get("/v1/chunkers", headers=headers)
    assert "access-control-allow-origin" not in response.headers


async def test_cors_allows_configured_origins():
    async with make_client(token=TOKEN, cors_origins=("https://app.example",)) as c:
        preflight = {
            "Origin": "https://app.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization",
        }
        response = await c.options("/v1/convert", headers=preflight)
        assert response.status_code == 200  # noqa: PLR2004
        assert response.headers["access-control-allow-origin"] == "https://app.example"
        assert "access-control-allow-credentials" not in response.headers

        response = await c.get("/v1/chunkers", headers={"Origin": "https://app.example"})
        assert response.status_code == 401  # noqa: PLR2004
        assert response.headers["access-control-allow-origin"] == "https://app.example"

        other = {**AUTH, "Origin": "https://evil.example"}
        response = await c.get("/v1/chunkers", headers=other)
        assert "access-control-allow-origin" not in response.headers


async def test_upload_over_limit_is_413(sent: list[Any]):
    async with make_client(token=TOKEN, max_upload_bytes=1024) as c:
        data = {"converter": UPSTAGE}
        files = _files(data=b"%PDF" + b"x" * 4096)
        response = await c.post("/v1/convert", files=files, data=data, headers=AUTH)
        assert response.status_code == 413  # noqa: PLR2004
        response = await c.post("/v1/convert", files=_files(), data=data, headers=AUTH)
        assert response.status_code == 200  # noqa: PLR2004
    assert len(sent) == 1


async def test_streamed_upload_over_limit_is_413(sent: list[Any]):
    """A body without Content-Length is cut off once it passes the limit."""
    boundary = "b0undary"
    head = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="converter"\r\n\r\n'
        f"{UPSTAGE}\r\n--{boundary}\r\nContent-Disposition: form-data; "
        f'name="file"; filename="doc.pdf"\r\nContent-Type: application/pdf\r\n\r\n'
    ).encode()

    async def body() -> AsyncIterator[bytes]:
        yield head
        for _ in range(100):
            yield b"x" * 1024
        yield f"\r\n--{boundary}--\r\n".encode()

    async with make_client(token=TOKEN, max_upload_bytes=4096) as c:
        headers = {**AUTH, "Content-Type": f"multipart/form-data; boundary={boundary}"}
        response = await c.post("/v1/convert", content=body(), headers=headers)
    assert "content-length" not in response.request.headers
    assert response.status_code == 413  # noqa: PLR2004
    assert not sent


def test_server_only_fields_cover_every_url_field():
    """A new config field holding a URL must be added to SERVER_ONLY_FIELDS."""
    from pydantic import HttpUrl
    from pydantic_settings import BaseSettings

    from docler_api.routes import SERVER_ONLY_FIELDS

    def subclasses(cls: type) -> list[type]:
        return [cls, *(k for sub in cls.__subclasses__() for k in subclasses(sub))]

    url_fields = {
        name
        for kls in subclasses(ProviderConfig)
        if issubclass(kls, BaseSettings)
        for name, field in kls.model_fields.items()
        if HttpUrl in getattr(field.annotation, "__args__", (field.annotation,))
        or any(part in name for part in ("url", "endpoint", "host", "api_base"))
    }
    assert url_fields <= SERVER_ONLY_FIELDS


@pytest.mark.parametrize("reload", [False, True])
def test_cli_api_passes_an_import_string(reload: bool, monkeypatch: pytest.MonkeyPatch):
    """Uvicorn's --reload needs the app as an import string, not an object."""
    from typer.testing import CliRunner
    import uvicorn

    from docler.__main__ import cli

    calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append((app, kw)))
    args = ["api", "--reload"] if reload else ["api"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    app, kwargs = calls[0]
    assert app == "docler_api.main:create_app"
    assert kwargs["factory"] is True
    assert kwargs["reload"] is reload


async def test_local_converter_is_cached_and_serialized(
    client: httpx2.AsyncClient, monkeypatch: pytest.MonkeyPatch
):
    """Concurrent requests for a local converter share one instance and run one at a time."""
    monkeypatch.setattr(routes, "_local_slots", WeakKeyDictionary())
    seen: list[DocumentConverter] = []
    active = 0
    peak_active = 0

    async def slow_convert(self: DocumentConverter, *_: Any, **__: Any) -> Document:
        nonlocal active, peak_active
        active += 1
        peak_active = max(peak_active, active)
        seen.append(self)
        await asyncio.sleep(0.02)
        active -= 1
        return Document(content="# ok", images=[], title="doc.pdf")

    monkeypatch.setattr(DocumentConverter, "convert_content", slow_convert)
    marker = '{"type": "marker"}'
    marker_other = '{"type": "marker", "dpi": 300}'
    n_requests = 6

    async def post_one(config: str = marker) -> httpx2.Response:
        data = {"converter": config}
        return await client.post("/v1/convert", files=_files(), data=data, headers=AUTH)

    responses = await asyncio.gather(*(post_one() for _ in range(n_requests)))
    assert all(r.status_code == 200 for r in responses)  # noqa: PLR2004
    assert len(seen) == n_requests
    assert len({id(c) for c in seen}) == 1
    assert peak_active == 1

    follow_up = await post_one()
    assert follow_up.status_code == 200  # noqa: PLR2004
    assert seen[-1] is seen[0]

    # Different settings share the slot: no two sets of models at work
    responses = await asyncio.gather(*(post_one(c) for c in (marker, marker_other) * 3))
    assert all(r.status_code == 200 for r in responses)  # noqa: PLR2004
    assert peak_active == 1


async def test_local_converter_cache_replaces_on_new_config_and_ignores_remote(
    client: httpx2.AsyncClient, sent: list[Any], monkeypatch: pytest.MonkeyPatch
):
    """Cache keeps only the latest local converter and is not evicted by remote converters."""
    monkeypatch.setattr(routes, "_local_slots", WeakKeyDictionary())
    marker_low = '{"type": "marker", "dpi": 150}'
    marker_high = '{"type": "marker", "dpi": 300}'

    for cfg in (marker_low, UPSTAGE, marker_low, marker_high, marker_high, marker_low):
        data = {"converter": cfg}
        response = await client.post("/v1/convert", files=_files(), data=data, headers=AUTH)
        assert response.status_code == 200, response.text  # noqa: PLR2004

    assert sent[2] is sent[0]  # marker_low survived an intervening remote upstage call
    assert sent[3] is not sent[0]  # marker_high replaced marker_low
    assert sent[4] is sent[3]  # marker_high was reused
    assert sent[5] is not sent[0]  # old marker_low was evicted once marker_high took the slot
