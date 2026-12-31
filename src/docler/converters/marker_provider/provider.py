"""Document converter using Marker's PDF processing."""

import pathlib
import threading
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from docler.converters.base import ConverterResult, DocumentConverter
from docler.converters.datalab_provider.utils import process_response
from docler.log import get_logger
from docler.pdf_utils import parse_page_range
from docler_config.converter_configs import MarkerConfig


logger = get_logger(__name__)


if TYPE_CHECKING:
    from io import BytesIO

    from marker.output import MarkdownOutput
    from schemez import MimeType

    from docler.common_types import PageRangeString, SupportedLanguage


ProviderType = Literal["gemini", "ollama", "vertex", "claude"]

PROVIDERS: dict[ProviderType, str] = {
    "gemini": "marker.services.gemini.GoogleGeminiService",
    "ollama": "marker.services.ollama.OllamaService",
    "vertex": "marker.services.vertex.GoogleVertexService",
    "claude": "marker.services.claude.ClaudeService",
}


class MarkerConverter(DocumentConverter[MarkerConfig]):
    """Document converter using Marker's PDF processing."""

    Config = MarkerConfig

    NAME = "marker"
    REQUIRED_PACKAGES: ClassVar = {"marker"}
    MAX_CONCURRENCY: ClassVar[int] = 1  # local ML models: one document at a time
    SUPPORTED_MIME_TYPES: ClassVar = {
        # PDF
        "application/pdf",
        # Images
        "image/jpeg",
        "image/png",
        "image/gif",
        "image/webp",
        "image/tiff",
        # EPUB
        "application/epub+zip",
        # Office Documents
        "application/msword",  # doc
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",  # docx
        "application/vnd.oasis.opendocument.text",  # odt
        # Spreadsheets
        "application/vnd.ms-excel",  # xls
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",  # xlsx
        "application/vnd.oasis.opendocument.spreadsheet",  # ods
        # Presentations
        "application/vnd.ms-powerpoint",  # ppt
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",  # pptx
        "application/vnd.oasis.opendocument.presentation",  # odp
        # HTML
        "text/html",
    }

    def __init__(
        self,
        languages: list[SupportedLanguage] | None = None,
        *,
        page_range: PageRangeString | None = None,
        dpi: int = 192,
        use_llm: bool = False,
        llm_provider: ProviderType | None = None,
    ) -> None:
        """Initialize the Marker converter.

        Args:
            page_range: Page range(s) to extract, like "1-5,7-10" (1-based)
            dpi: DPI setting for image extraction.
            languages: Languages to use for OCR.
            use_llm: Whether to use LLM for enhanced accuracy (always on with an llm_provider).
            llm_provider: Language model provider to use for OCR. Marker's default is Gemini.
        """
        super().__init__(languages=languages, page_range=page_range)
        self.dpi = dpi
        self.use_llm = use_llm
        self.config: dict[str, Any] = {
            "output_format": "markdown",
            "highres_image_dpi": dpi,
            "paginate_output": True,
            "use_llm": use_llm or llm_provider is not None,
        }
        if languages:
            self.config["languages"] = ",".join(languages)
        if page_range:
            # 0-based; only marker's command line parses range strings
            self.config["page_range"] = sorted(parse_page_range(page_range, shift=-1))
        self.llm_provider: ProviderType | None = llm_provider
        self._artifacts: dict[str, Any] | None = None
        self._artifacts_lock = threading.Lock()

    def _get_artifacts(self) -> dict[str, Any]:
        """Load marker's models (GBs, seconds) once per converter."""
        from marker.models import create_model_dict

        with self._artifacts_lock:
            if self._artifacts is None:
                self._artifacts = create_model_dict()
            return self._artifacts

    def _convert_sync(self, data: BytesIO, mime_type: MimeType) -> ConverterResult:
        """Implementation of abstract method.

        Marker requires a file path, so we write to a temporary file.
        """
        from marker.converters.pdf import PdfConverter

        # Marker needs a file path, so use temp file
        tmp = self._write_temp_file(data, mime_type)
        try:
            service = PROVIDERS.get(self.llm_provider) if self.llm_provider else None
            artifacts = self._get_artifacts()
            config = dict(self.config)
            if self.page_range:
                config["page_range"] = sorted(parse_page_range(self.page_range, shift=-1))
            else:
                config.pop("page_range", None)
            converter = PdfConverter(artifact_dict=artifacts, llm_service=service, config=config)
            rendered: MarkdownOutput = converter(tmp.name)
            content, images = process_response(rendered.model_dump())
            return ConverterResult(content=content, images=images)
        finally:
            tmp.close()
            pathlib.Path(tmp.name).unlink()


if __name__ == "__main__":
    import devtools

    async def main() -> None:
        # # Example usage with PDF
        pdf_path = "/home/phil65/dev/aistack-lab/sap_dokus_pdf/CCM_CONV.pdf"
        converter = MarkerConverter()
        result = await converter.convert_file(pdf_path)

        # Example usage with image
        # img_path = "E:/sap.png"
        # result = anyenv.run_sync(converter.convert_file(img_path))
        devtools.debug(result.content)
        await result.export_to_directory(".")

    import asyncio

    asyncio.run(main())
