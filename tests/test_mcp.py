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
