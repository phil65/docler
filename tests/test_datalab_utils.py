"""DataLab API client: submit, then poll the check URL (against a local server)."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import threading
from typing import Any, Self

import anyenv
import pytest

from docler.converters.datalab_provider import utils
from docler.converters.datalab_provider.provider import DataLabConverter
from docler.mime_types import DOCX_MIME_TYPE


def test_page_breaks_around_empty_pages():
    markdown = "first\n\n{1}-----\n\n{2}-----\n\n{3}-----\n\nlast"
    content, _ = utils.process_response({"markdown": markdown})
    markers = [utils.create_page_break(next_page=n) for n in (2, 3, 4)]
    assert content == "\n\n".join(["first", *markers, "last"])


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.connections = 0
        self.polls = 0
        self.upload = b""
        self.post_paths: list[str] = []
        self.api_keys: list[str | None] = []
        self.result_payload: dict[str, Any] = {
            "status": "complete",
            "success": True,
            "markdown": "# Hi",
        }


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Server

    def setup(self) -> None:
        super().setup()
        self.server.connections += 1

    def log_message(self, *args: object) -> None:
        pass

    def _json(self, data: object) -> None:
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        self.server.post_paths.append(self.path)
        self.server.upload = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.server.api_keys.append(self.headers.get("X-Api-Key"))
        base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self._json({"success": True, "request_check_url": f"{base}/check/1"})

    def do_GET(self) -> None:
        self.server.api_keys.append(self.headers.get("X-Api-Key"))
        self.server.polls += 1
        if self.server.polls < 3:  # noqa: PLR2004
            self._json({"status": "processing"})
        else:
            self._json(self.server.result_payload)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch):
    srv = _Server()
    threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
    monkeypatch.setattr(utils, "API_BASE", f"http://127.0.0.1:{srv.server_address[1]}")
    monkeypatch.setattr(utils, "POLL_INTERVAL", 0)
    yield srv
    srv.shutdown()
    srv.server_close()


async def test_get_response_submits_and_polls_over_one_connection(server: _Server):
    result = await utils.get_response({"output_format": "markdown"}, {"file": b"%PDF"}, "key")
    assert result["markdown"] == "# Hi"
    assert server.polls == 3  # noqa: PLR2004
    assert server.api_keys == ["key"] * 4
    assert server.connections == 1


@pytest.mark.parametrize(
    ("name", "mime"), [("photo.JPG", "image/jpeg"), ("plot.svg", "image/svg+xml")]
)
def test_image_mime_type(name: str, mime: str):
    _, images = utils.process_response({"markdown": "", "images": {name: "SU1H"}})
    assert images[0].mime_type == mime


@pytest.mark.parametrize(
    ("name", "mode", "format_name", "suffix", "mime"),
    [
        ("figure.png", "RGBA", "PNG", "png", "image/png"),
        ("photo.JPG", "RGB", "JPEG", "jpg", "image/jpeg"),
        ("photo.JPG", "RGBA", "PNG", "png", "image/png"),
    ],
)
def test_marker_image_bytes_match_filename_and_mime(
    name: str, mode: str, format_name: str, suffix: str, mime: str
):
    pil = pytest.importorskip("PIL.Image")
    content, images = utils.process_response({
        "markdown": f"![original]({name})",
        "images": {name: pil.new(mode, (2, 2))},
    })

    assert content == f"![img-0](img-0.{suffix})"
    assert images[0].filename == f"img-0.{suffix}"
    assert images[0].mime_type == mime
    with pil.open(BytesIO(images[0].content)) as decoded:
        assert decoded.format == format_name
        assert decoded.mode == mode


async def test_office_upload_filename(server: _Server):
    await DataLabConverter(api_key="key").convert_content(b"office", DOCX_MIME_TYPE)
    assert b'filename="document.docx"' in server.upload


async def test_convert_uses_convert_endpoint_and_sends_mode(server: _Server):
    converter = DataLabConverter(api_key="key", languages=["en", "de"], mode="fast")
    await converter.convert_content(b"office", DOCX_MIME_TYPE)
    assert server.post_paths == ["/convert"]
    assert b'name="mode"\r\n\r\nfast' in server.upload
    assert b'name="langs"' not in server.upload
    assert b'name="force_ocr"' not in server.upload
    assert b'name="use_llm"' not in server.upload


def test_use_llm_deprecated_maps_to_accurate_mode():
    with pytest.warns(DeprecationWarning, match="use_llm"):
        converter = DataLabConverter(api_key="key", use_llm=True)
    assert converter.mode == "accurate"
    assert converter.price_per_page is None


def test_force_ocr_removed():
    with pytest.raises(TypeError):
        DataLabConverter(api_key="key", force_ocr=True)  # type: ignore[call-arg]  # ty: ignore[unknown-argument]


async def test_convert_uses_cost_breakdown_from_response(server: _Server):
    breakdown = {"list_cost_cents": 1.5, "final_cost_cents": 1.25}
    server.result_payload = {
        "status": "complete",
        "success": True,
        "markdown": "# Costed",
        "page_count": 3,
        "cost_breakdown": breakdown,
    }
    doc = await DataLabConverter(api_key="key").convert_content(b"office", DOCX_MIME_TYPE)
    assert doc.metadata["conversion_cost_usd"] == pytest.approx(0.0125)
    assert doc.metadata["cost_breakdown"] == breakdown
    assert doc.metadata["pages_processed"] == 3  # noqa: PLR2004


async def test_convert_without_cost_breakdown_omits_conversion_cost(server: _Server):
    doc = await DataLabConverter(api_key="key").convert_content(b"office", DOCX_MIME_TYPE)
    assert "conversion_cost_usd" not in doc.metadata


class _ScriptedServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, responses: list[tuple[int, dict[str, Any], dict[str, str]]]) -> None:
        super().__init__(("127.0.0.1", 0), _ScriptedHandler)
        self.responses = list(responses)
        self.methods: list[str] = []


class _ScriptedHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _ScriptedServer

    def log_message(self, *args: object) -> None:
        pass

    def _reply(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.server.methods.append(self.command)
        status, payload, extra_headers = self.server.responses.pop(0)
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in extra_headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._reply()

    def do_POST(self) -> None:
        self._reply()


@pytest.mark.parametrize("transient_status", [408, 429, 500, 502, 529])
async def test_get_response_retries_transient_poll_errors(
    transient_status: int, monkeypatch: pytest.MonkeyPatch
):
    srv = _ScriptedServer([])
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    srv.responses = [
        (200, {"success": True, "request_check_url": f"{base}/check"}, {}),
        (200, {"status": "processing"}, {}),
        (transient_status, {"detail": "Temporary issue"}, {"Retry-After": "0"}),
        (200, {"status": "complete", "success": True, "markdown": "the result"}, {}),
    ]
    threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
    monkeypatch.setattr(utils, "API_BASE", base)
    monkeypatch.setattr(utils, "POLL_INTERVAL", 0)
    try:
        result = await utils.get_response({"output_format": "markdown"}, {"file": b"%PDF"}, "k")
    finally:
        srv.shutdown()
        srv.server_close()
    assert result["markdown"] == "the result"
    assert srv.methods == ["POST", "GET", "GET", "GET"]


async def test_get_response_includes_detail_on_auth_error(monkeypatch: pytest.MonkeyPatch):
    srv = _ScriptedServer([(401, {"detail": "Invalid API key provided."}, {})])
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
    monkeypatch.setattr(utils, "API_BASE", base)
    monkeypatch.setattr(utils, "POLL_INTERVAL", 0)
    try:
        with pytest.raises(anyenv.ResponseError, match=r"Invalid API key provided\."):
            await utils.get_response({"output_format": "markdown"}, {"file": b"%PDF"}, "bad")
    finally:
        srv.shutdown()
        srv.server_close()
    assert srv.methods == ["POST"]


async def test_get_response_fails_after_max_consecutive_poll_errors(
    monkeypatch: pytest.MonkeyPatch,
):
    srv = _ScriptedServer([])
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    srv.responses = [
        (200, {"success": True, "request_check_url": f"{base}/check"}, {}),
        *[(503, {"detail": "Service overloaded"}, {}) for _ in range(3)],
    ]
    threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
    monkeypatch.setattr(utils, "API_BASE", base)
    monkeypatch.setattr(utils, "POLL_INTERVAL", 0)
    monkeypatch.setattr(utils, "MAX_POLL_ERRORS", 3)
    try:
        with pytest.raises(anyenv.ResponseError, match="Service overloaded"):
            await utils.get_response({"output_format": "markdown"}, {"file": b"%PDF"}, "k")
    finally:
        srv.shutdown()
        srv.server_close()
    assert srv.methods == ["POST", "GET", "GET", "GET"]


async def test_get_response_retries_connection_error(monkeypatch: pytest.MonkeyPatch):
    polls = 0

    class FakeSession:
        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            pass

        async def post(self, *args: Any, **kwargs: Any) -> Any:
            class _Resp:
                def json(self) -> dict[str, Any]:
                    return {"success": True, "request_check_url": "https://example.invalid/check"}

            return _Resp()

        async def get_json(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            nonlocal polls
            polls += 1
            if polls == 1:
                raise anyenv.RequestError("Connection reset")
            return {"status": "complete", "success": True, "markdown": "recovered"}

    monkeypatch.setattr(utils.anyenv, "http_session", FakeSession)
    monkeypatch.setattr(utils, "POLL_INTERVAL", 0)
    result = await utils.get_response({"output_format": "markdown"}, {"file": b"%PDF"}, "k")
    assert result["markdown"] == "recovered"
    assert polls == 2  # noqa: PLR2004


def test_retry_delay_honors_retry_after_and_backoff(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(utils, "POLL_INTERVAL", 2)

    class _FakeResp:
        def __init__(self, headers: dict[str, str]) -> None:
            self.status_code = 429
            self.headers = headers

    err_with_header = anyenv.ResponseError("HTTP Error 429", _FakeResp({"retry-after": "7.5"}))  # type: ignore[arg-type]
    assert utils._retry_delay(err_with_header, 1) == 7.5  # noqa: PLR2004

    err_no_header = anyenv.ResponseError("HTTP Error 503", _FakeResp({}))  # type: ignore[arg-type]
    assert utils._retry_delay(err_no_header, 1) == 2.0  # noqa: PLR2004
    assert utils._retry_delay(err_no_header, 2) == 4.0  # noqa: PLR2004
    assert utils._retry_delay(err_no_header, 3) == 8.0  # noqa: PLR2004
