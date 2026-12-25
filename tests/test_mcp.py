"""Tests for the MCP server and its CLI command."""

from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner


pytest.importorskip("fastmcp")

from fastmcp import Client

from docler.__main__ import cli
from docler.converters.base import DocumentConverter
from docler_mcp import server


if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
def test_http_transports_bind_to_loopback_by_default(
    monkeypatch: pytest.MonkeyPatch, transport: str
):
    # The tool reads and writes any path with the server's API keys and has no auth:
    # it used to listen on 0.0.0.0 unless told otherwise.
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(server.mcp, "run", lambda **kwargs: calls.append(kwargs))
    result = CliRunner().invoke(cli, ["mcp", "--transport", transport])
    assert result.exit_code == 0, result.output
    assert calls == [{"transport": transport, "host": "127.0.0.1", "port": 8000}]


async def test_unavailable_provider_is_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(DocumentConverter, "get_available_providers", classmethod(lambda c: []))
    source = tmp_path / "doc.txt"
    source.write_text("text")
    target = tmp_path / "out"
    async with Client(server.mcp) as client:
        result = await client.call_tool(
            "convert_to_markdown",
            {"source_path": str(source), "target_folder": str(target), "provider": "mistral"},
        )
    assert "mistral" in result.data
    assert "not available" in result.data
    assert not target.exists()


async def test_converting_two_files_into_same_folder_does_not_overwrite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from typing import ClassVar

    from docler.converters.base import ConverterResult
    from docler.markdown import Image

    monkeypatch.setattr(DocumentConverter, "registry", dict(DocumentConverter.registry))

    class FakeConverter(DocumentConverter):
        NAME = "markitdown"
        REQUIRED_PACKAGES: ClassVar[set[str]] = {"_nonexistent_test_pkg_"}
        SUPPORTED_MIME_TYPES: ClassVar[set[str]] = {"text/plain"}

        def _convert_sync(self, data: Any, mime_type: Any) -> ConverterResult:
            text = data.read().decode()
            img = Image(
                id="img-0",
                content=text.encode(),
                mime_type="image/png",
                filename="img-0.png",
            )
            return ConverterResult(content=f"{text}\n\n![img-0](img-0.png)", images=[img])

    monkeypatch.setattr(
        DocumentConverter,
        "get_available_providers",
        classmethod(lambda c: [FakeConverter]),
    )
    target = tmp_path / "out"
    for name in ("report", "invoice"):
        source = tmp_path / f"{name}.txt"
        source.write_text(f"text of the {name}", encoding="utf-8")
        async with Client(server.mcp) as client:
            result = await client.call_tool(
                "convert_to_markdown",
                {
                    "source_path": str(source),
                    "target_folder": str(target),
                    "provider": "markitdown",
                },
            )
        assert str(target / name) in result.data

    assert "text of the report" in (target / "report" / "document.md").read_text(encoding="utf-8")
    assert "text of the invoice" in (target / "invoice" / "document.md").read_text(encoding="utf-8")
    assert (target / "report" / "img-0.png").read_bytes() == b"text of the report"
    assert (target / "invoice" / "img-0.png").read_bytes() == b"text of the invoice"
