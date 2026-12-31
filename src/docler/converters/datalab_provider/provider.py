"""Document converter using DataLab's API."""

from typing import TYPE_CHECKING, Any, ClassVar, Literal
import warnings

from docler.converters.base import ConverterResult, DocumentConverter
from docler.converters.datalab_provider.utils import get_response, process_response
from docler.log import get_logger
from docler.mime_types import guess_extension
from docler.pdf_utils import shift_page_range
from docler.utils import get_api_key
from docler_config.converter_configs import DataLabConfig


if TYPE_CHECKING:
    from io import BytesIO

    from schemez import MimeType

    from docler.common_types import PageRangeString, SupportedLanguage


logger = get_logger(__name__)

Mode = Literal["lite", "fast", "balanced", "accurate"]

# See https://www.datalab.to/app/reference
# https://www.datalab.to/openapi.json


class DataLabConverter(DocumentConverter[DataLabConfig]):
    """Document converter using DataLab's API."""

    Config = DataLabConfig

    NAME = "datalab"
    SUPPORTED_MIME_TYPES: ClassVar[set[str]] = {
        # PDF
        "application/pdf",
        # Images
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/gif",
        "image/tiff",
        "image/jpg",
        # Office Documents
        "application/msword",  # doc
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",  # docx
        # Presentations
        "application/vnd.ms-powerpoint",  # ppt
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",  # pptx
    }

    def __init__(
        self,
        languages: list[SupportedLanguage] | None = None,
        *,
        page_range: PageRangeString | None = None,
        api_key: str | None = None,
        mode: Mode | None = None,
        use_llm: bool = False,
        max_pages: int | None = None,
    ) -> None:
        """Initialize the DataLab converter.

        Args:
            page_range: Page range(s) to extract, like "1-5,7-10" (1-based)
            api_key: DataLab API key.
            languages: Languages to use (ignored by DataLab's /api/v1/convert endpoint).
            mode: Processing mode: "lite", "fast", "balanced", or "accurate".
            use_llm: Deprecated. Maps to ``mode="accurate"`` when ``mode`` is not set.
            max_pages: Process at most this many pages.
        """
        super().__init__(languages=languages, page_range=page_range)
        self.api_key = api_key or get_api_key("DATALAB_API_KEY")
        if use_llm:
            warnings.warn(
                "`use_llm` is deprecated by Datalab's /api/v1/convert endpoint; "
                "use `mode='accurate'` instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.use_llm = use_llm
        self.mode: Mode = mode if mode is not None else ("accurate" if use_llm else "balanced")
        self.max_pages = max_pages
        self.add_page_breaks = True

    async def _convert_async(self, data: BytesIO, mime_type: MimeType) -> ConverterResult:
        """Convert a file using DataLab's API.

        Args:
            data: File content as BytesIO.
            mime_type: MIME type of the file.

        Returns:
            Intermediate conversion result.

        Raises:
            ValueError: If conversion fails.
        """
        form: dict[str, Any] = {
            "output_format": "markdown",
            "paginate": self.add_page_breaks,
            "mode": self.mode,
        }
        file_content = data.read()
        # Use a generic filename since we don't have path info
        ext = guess_extension(mime_type) or f".{mime_type.split('/')[-1]}"
        filename = f"document{ext}"
        files = {"file": (filename, file_content, mime_type)}
        if self.max_pages is not None:
            form["max_pages"] = str(self.max_pages)
        if self.page_range:
            # DataLab expects 0-based indexes in page_range
            rng = shift_page_range(self.page_range, shift=-1) if self.page_range else None
            form["page_range"] = rng
        result = await get_response(form, files, self.api_key)
        md_content, images = process_response(result)
        metadata: dict[str, Any] = {}
        cost_breakdown = result.get("cost_breakdown")
        if isinstance(cost_breakdown, dict):
            metadata["cost_breakdown"] = cost_breakdown
            final_cost_cents = cost_breakdown.get("final_cost_cents")
            if isinstance(final_cost_cents, (int, float)) and not isinstance(
                final_cost_cents, bool
            ):
                metadata["conversion_cost_usd"] = final_cost_cents / 100
        page_count = result.get("page_count")
        if isinstance(page_count, int) and not isinstance(page_count, bool):
            metadata["pages_processed"] = page_count
        return ConverterResult(content=md_content.strip(), images=images, metadata=metadata)


if __name__ == "__main__":
    import anyenv

    pdf_path = "src/docler/resources/pdf_sample.pdf"
    converter = DataLabConverter()
    result = anyenv.run_sync(converter.convert_file(pdf_path))
    print(result)
