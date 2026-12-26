"""API route implementations for Docler."""

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import anyenv
from fastapi import HTTPException
from pydantic import TypeAdapter, ValidationError
from pypdf.errors import PyPdfError

from docler.log import get_logger
from docler.mime_types import guess_mime_type
from docler.pdf_utils import get_pdf_info
from docler_api.models import ConvertResponse, ImagesMode, build_response
from docler_config.chunker_configs import ChunkerConfig
from docler_config.converter_configs import ConverterConfig


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from fastapi import UploadFile
    from pydantic_core import ErrorDetails

    from docler.converters.base import DocumentConverter
    from docler.models import PageMetadata


logger = get_logger(__name__)

config_adapter = TypeAdapter[ConverterConfig](ConverterConfig)
chunker_config_adapter = TypeAdapter[ChunkerConfig](ChunkerConfig)

# Fields that pick the host a provider sends the server's API keys (from env) and the
# uploaded file to. Clients must not set them: the server configures them via env
# (UPSTAGE_BASE_URL, AZURE_DOC_INTELLIGENCE_ENDPOINT, DOCLING_REMOTE_ENDPOINT).
# Keys are compared lowercased: pydantic-settings matches field names case-insensitively.
SERVER_ONLY_FIELDS = frozenset({"base_url", "endpoint"})


class _LocalSlot:
    """Local models are loaded and used one at a time, and the last converter is kept.

    One for each event loop.
    """

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.key: str | None = None
        self.converter: DocumentConverter[Any] | None = None


_local_slots: WeakKeyDictionary[asyncio.AbstractEventLoop, _LocalSlot] = WeakKeyDictionary()


@asynccontextmanager
async def _open_converter(config: ConverterConfig) -> AsyncGenerator[DocumentConverter[Any]]:
    """A converter for one document.

    Converters that take one document at a time keep their models (GBs), so the last one is used
    again for the same config. All of them share one slot, whatever their config is. Creating a
    converter doesn't load the models yet.
    """
    key = config.model_dump_json()
    slot = _local_slots.setdefault(asyncio.get_running_loop(), _LocalSlot())
    converter = None if slot.key == key else config.get_provider()
    if converter is not None and converter.MAX_CONCURRENCY > 1:
        yield converter
        return
    async with slot.lock:
        if slot.key != key or slot.converter is None:  # Also if replaced while waiting
            slot.key = slot.converter = None  # Free the old models before new ones are loaded
            slot.converter = converter or config.get_provider()
            slot.key = key
        yield slot.converter


def _find_server_only_fields(value: Any, path: str = "") -> list[str]:
    match value:
        case dict():
            found = [f"{path}{k}" for k in value if str(k).lower() in SERVER_ONLY_FIELDS]
            for k, v in value.items():
                # agentpool imports a model "import:package.attribute", which runs code.
                if str(k).lower() == "model" and str(v).strip().lower().startswith("import:"):
                    found.append(f"{path}{k} (import:...)")
                found.extend(_find_server_only_fields(v, f"{path}{k}."))
            return found
        case list():
            return [
                f for i, v in enumerate(value) for f in _find_server_only_fields(v, f"{path}{i}.")
            ]
        case _:
            return []


def _set_by_client(config: Any, loc: tuple[int | str, ...]) -> bool:
    """Whether an error location of a config points into the data the client sent."""
    for part in loc:
        match config:
            case dict():
                values = {str(k).lower(): v for k, v in config.items()}
                key = str(part).lower()
                if key in values:
                    config = values[key]
                elif part != config.get("type"):  # the type is part of a config's location
                    return False
            case list() if isinstance(part, int) and part < len(config):
                config = config[part]
            case _:
                return True
    return True


def _describe_error(error: ErrorDetails, config: Any) -> str:
    """Describe a validation error without its input.

    Fields the client didn't send come from the server's environment: the message, which
    can quote the value, is left out for them.
    """
    loc = error["loc"]
    name = ".".join(str(part) for part in loc)
    msg = error["msg"] if _set_by_client(config, loc) else "Invalid value set on the server"
    return f"{name}: {msg}" if name else msg


def parse_client_config[T](adapter: TypeAdapter[T], config: str) -> T:
    """Parse a config sent by a client, rejecting fields only the server may set.

    Keys that aren't fields, such as the init arguments of pydantic-settings, are refused
    by `ProviderConfig`.

    Raises:
        HTTPException: 400 if the JSON is invalid or sets a server-only or unknown field.
    """
    try:
        config_dict = anyenv.load_json(config)
    except anyenv.JsonLoadError as e:
        raise HTTPException(status_code=400, detail=f"Invalid config JSON: {e}") from e
    if forbidden := _find_server_only_fields(config_dict):
        detail = f"Config fields can only be set on the server: {', '.join(forbidden)}"
        raise HTTPException(status_code=400, detail=detail)
    try:
        return adapter.validate_python(config_dict)
    except ValidationError as e:
        errors = e.errors(include_url=False, include_context=False, include_input=False)
        detail = "; ".join(_describe_error(error, config_dict) for error in errors)
        raise HTTPException(status_code=400, detail=f"Invalid config: {detail}") from e


def _describe_value_error(error: ValueError) -> str:
    """Text of a conversion error for the client.

    The text of other libraries' errors can hold the server's URLs and keys: of an error that
    is or wraps one, only its type and HTTP status are told.
    """
    cause: BaseException | None = error
    while cause:
        if type(cause) is not ValueError and not isinstance(cause, PyPdfError):
            logger.warning("Conversion failed", exc_info=error)
            status = getattr(getattr(cause, "response", None), "status_code", None)
            return type(cause).__name__ + (f" (HTTP {status})" if status else "")
        cause = cause.__cause__
    return str(error)


def _mime_type(file: UploadFile) -> str:
    known = guess_mime_type(file.filename or "")
    return known or file.content_type or "application/octet-stream"


async def convert(
    file: UploadFile,
    converter: str,
    chunker: str | None = None,
    pdf_password: str | None = None,
    images: ImagesMode = "inline",
) -> ConvertResponse:
    """Convert a document and, with a chunker config, chunk it.

    Args:
        file: The document file.
        converter: Converter configuration JSON.
        chunker: Chunker configuration JSON (optional).
        pdf_password: Password for encrypted PDF files.
        images: `inline` (base64, each image once) or `none` (ids and metadata only).

    Raises:
        HTTPException: 400 for a bad config or document, 401 for a wrong PDF password,
            500 for other conversion errors.
    """
    converter_config = parse_client_config(config_adapter, converter)
    chunker_config = parse_client_config(chunker_config_adapter, chunker) if chunker else None
    content = await file.read()
    try:
        async with _open_converter(converter_config) as provider:
            document = await provider.convert_content(
                content=content,
                mime_type=_mime_type(file),
                source_path=file.filename,
                title=file.filename,
                pdf_password=pdf_password,
            )
        chunks = None
        if chunker_config:
            chunks = (await chunker_config.get_provider().chunk(document)).chunks
    except HTTPException:
        raise
    except ValueError as e:
        text = _describe_value_error(e)
        if "password" in text.lower():
            status_code = 401 if "incorrect" in text.lower() else 400
            raise HTTPException(status_code=status_code, detail=text) from e
        raise HTTPException(status_code=400, detail=f"Error during conversion: {text}") from e
    except Exception as e:
        logger.exception("Conversion failed")
        detail = f"Error during conversion: {type(e).__name__} (see the server log)"
        raise HTTPException(status_code=500, detail=detail) from e
    return build_response(document, chunks, images)


async def list_converters() -> dict[str, list[dict[str, Any]]]:
    """List all available converters."""
    from docler.converters.registry import ConverterRegistry

    registry = ConverterRegistry.create_default()

    converters = [
        {
            "name": converter.NAME,
            "supported_mime_types": list(converter.SUPPORTED_MIME_TYPES),
            "config_type": converter.__class__.Config.__name__,
            "config_schema": converter.__class__.Config.model_json_schema(),
        }
        for converter in registry._converters
    ]

    return {"converters": converters}


async def list_chunkers() -> dict[str, list[dict[str, Any]]]:
    """List all available chunkers."""
    # Chunkers register on import; docler.chunkers itself imports none of them.
    import docler.chunkers.ai_chunker
    from docler.chunkers.base import TextChunker
    import docler.chunkers.llamaindex_chunker
    import docler.chunkers.markdown_chunker
    import docler.chunkers.token_chunker  # noqa: F401

    chunker_classes = TextChunker[Any].get_available_providers()
    chunkers = [
        {
            "name": chunker_class.NAME,
            "config_type": chunker_class.Config.__name__,
            "config_schema": chunker_class.Config.model_json_schema(),
        }
        for chunker_class in chunker_classes
        if chunker_class.has_required_packages()
    ]

    return {"chunkers": chunkers}


async def get_pdf_metadata(file: UploadFile, pdf_password: str | None = None) -> PageMetadata:
    """Get PDF metadata including page count and document information.

    Args:
        file: The PDF file to analyze
        pdf_password: Password for encrypted PDF files

    Returns:
        PageMetadata containing document information

    Raises:
        HTTPException: If file is invalid or processing fails
    """
    if _mime_type(file) != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    try:
        content = await file.read()
        # pypdf reads every page: keep it off the event loop (it serves all requests).
        metadata = await anyenv.run_in_thread(get_pdf_info, content, pdf_password)
    except ValueError as e:
        if "Incorrect password" in str(e):
            raise HTTPException(status_code=401, detail="Incorrect PDF password") from e
        raise HTTPException(status_code=400, detail=f"Failed to process PDF: {e!s}") from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error processing PDF: {e!s}") from e
    else:
        return metadata
