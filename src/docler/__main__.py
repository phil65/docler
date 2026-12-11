"""Command line interface for Docler document converter."""

from enum import StrEnum
import os
import pathlib
import subprocess
import sys

import typer

from docler.log import get_logger


cli = typer.Typer(help="Docler document converter CLI", no_args_is_help=True)

logger = get_logger(__name__)

PACKAGE_DIR = pathlib.Path(__file__).parent.parent / "docler_streamlit"


class TransportType(StrEnum):
    """Transport protocol types for MCP server."""

    STDIO = "stdio"
    SSE = "sse"
    STREAMABLE_HTTP = "streamable-http"


@cli.command("chunk_ui")
def chunk_ui() -> None:
    """Start the Streamlit web interface."""
    app_path = str(PACKAGE_DIR / "chunk_app.py")
    try:
        cmd = [sys.executable, "-m", "streamlit", "run", app_path]
        subprocess.run(cmd, env=os.environ.copy(), check=True)
    except subprocess.CalledProcessError as e:
        # msg = f"Failed to start Streamlit: {e}"
        raise typer.Exit(1) from e
    except KeyboardInterrupt:
        logger.info("Shutting down...")


@cli.command("ocr_ui")
def ocr_ui() -> None:
    """Start the Streamlit web interface."""
    app_path = str(PACKAGE_DIR / "ocr_app.py")
    try:
        cmd = [sys.executable, "-m", "streamlit", "run", app_path]
        subprocess.run(cmd, env=os.environ.copy(), check=True)
    except subprocess.CalledProcessError as e:
        # msg = f"Failed to start Streamlit: {e}"
        raise typer.Exit(1) from e
    except KeyboardInterrupt:
        logger.info("Shutting down...")


@cli.command()
def api(
    host: str = typer.Option(
        "127.0.0.1", help="Host to bind to (other than loopback: needs DOCLER_API_TOKEN)"
    ),
    port: int = typer.Option(8000, help="Port to bind to"),
    log_level: str = typer.Option("info", help="Log level"),
    reload: bool = typer.Option(False, help="Enable auto-reload on file changes"),
) -> None:
    """Start the Docler API server."""
    try:
        # Lazy import to avoid unnecessary dependencies if not using the API
        import fastapi  # noqa: F401
        import uvicorn

        from docler_api.settings import ApiSettings, check_bind

        settings = ApiSettings.from_env()
        try:
            check_bind(host, settings)
        except RuntimeError as e:
            logger.error(str(e))  # noqa: TRY400
            raise typer.Exit(1) from e
        # An import string (the factory reads the same env settings), as --reload needs.
        uvicorn.run(
            "docler_api.main:create_app",
            factory=True,
            host=host,
            port=port,
            log_level=log_level,
            reload=reload,
        )
    except ImportError as e:
        msg = f"Failed to import API components: {e}. Is the 'server' extra installed?"
        logger.exception(msg)
        raise typer.Exit(1) from e
    except KeyboardInterrupt:
        logger.info("Shutting down...")


@cli.command()
def mcp(
    transport: TransportType = typer.Option(  # noqa: B008
        TransportType.STDIO, help="Transport protocol to use"
    ),
    host: str = typer.Option(
        "127.0.0.1",
        help="Host to bind the server to (sse / streamable-http; the server has no auth)",
    ),
    port: int = typer.Option(8000, help="Port to bind the server to"),
) -> None:
    """Start the MCP server."""
    try:
        # Lazy import to avoid unnecessary dependencies if not using MCP
        from docler_api.settings import is_loopback
        from docler_mcp.server import mcp as mcp_server

        if transport != TransportType.STDIO and not is_loopback(host):
            # The tool reads and writes any path and uses the server's API keys.
            msg = "MCP server on %r has no authentication: anyone who reaches it can use it"
            logger.warning(msg, host)

        match transport:
            case TransportType.STDIO:
                mcp_server.run(transport="stdio")
            case TransportType.SSE:
                mcp_server.run(transport="sse", host=host, port=port)
            case TransportType.STREAMABLE_HTTP:
                mcp_server.run(transport="streamable-http", host=host, port=port)
    except ImportError as e:
        msg = f"Failed to import MCP components: {e}. Is the 'mcp' extra installed?"
        logger.exception(msg)
        raise typer.Exit(1) from e
    except KeyboardInterrupt:
        logger.info("Shutting down...")


def main() -> None:
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()
