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


async def test_conversions_keep_markdown_and_images_separate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from typing import ClassVar

    from docler.converters.base import ConverterResult
    from docler.markdown import Image

    monkeypatch.setattr(DocumentConverter, "registry", dict(DocumentConverter.registry))

    class FakeConverter(DocumentConverter):
        NAME = "markitdown"
        REQUIRED_PACKAGES: ClassVar[set[str]] = {"_nonexistent_test_pkg_"}
        SUPPORTED_MIME_TYPES: ClassVar[set[str]] = {"text/plain", "text/html"}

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
    notes = target / "notes" / "document.md"
    notes.parent.mkdir(parents=True)
    notes.write_text("unrelated notes", encoding="utf-8")

    async with Client(server.mcp) as client:
        for name, folder, text in [
            ("report.txt", "report", "original"),
            ("invoice.txt", "invoice", "invoice"),
            ("report.html", "report-2", "html"),
            ("other/report.txt", "report-3", "other"),
            ("report.html", "report-2", "updated html"),
            ("notes.txt", "notes-2", "new notes"),
        ]:
            source = tmp_path / name
            source.parent.mkdir(exist_ok=True)
            source.write_text(text, encoding="utf-8")
            result = await client.call_tool(
                "convert_to_markdown",
                {
                    "source_path": str(source),
                    "target_folder": str(target),
                    "provider": "markitdown",
                },
            )
            assert f"Files created in {target / folder}:" in result.data

    assert notes.read_text(encoding="utf-8") == "unrelated notes"
    for folder, text in [
        ("report", "original"),
        ("invoice", "invoice"),
        ("report-2", "updated html"),
        ("report-3", "other"),
        ("notes-2", "new notes"),
    ]:
        assert text in (target / folder / "document.md").read_text(encoding="utf-8").splitlines()
        assert (target / folder / "img-0.png").read_bytes() == text.encode()
