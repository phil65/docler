"""Document converter using LlamaParse."""

import pathlib
from typing import TYPE_CHECKING, Any, ClassVar

from docler.converters.base import ConverterResult, DocumentConverter
from docler.converters.exceptions import ConverterError
from docler.converters.llamaparse_provider.utils import process_response
from docler.log import get_logger
from docler.pdf_utils import shift_page_range
from docler.utils import get_api_key
from docler_config.converter_configs import LlamaParseConfig


if TYPE_CHECKING:
    from io import BytesIO

    from schemez import MimeType

    from docler.common_types import PageRangeString, SupportedLanguage
    from docler_config.converter_configs import LlamaParseMode, LlamaParseTier


logger = get_logger(__name__)


class LlamaParseConverter(DocumentConverter[LlamaParseConfig]):
    """Document converter using LlamaParse."""

    Config = LlamaParseConfig

    NAME = "llamaparse"
    REQUIRED_PACKAGES: ClassVar = {"llama-parse"}
    SUPPORTED_MIME_TYPES: ClassVar[set[str]] = {
        # PDF
        "application/pdf",
        # Office Documents
        "application/msword",  # .doc
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",  # .docx
        "application/vnd.ms-word.document.macroEnabled.12",  # .docm
        "application/vnd.ms-powerpoint",  # .ppt
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",  # .pptx
        "application/vnd.ms-powerpoint.presentation.macroEnabled.12",  # .pptm
        "application/vnd.ms-excel",  # .xls
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",  # .xlsx
        "application/vnd.ms-excel.sheet.macroEnabled.12",  # .xlsm
        "application/vnd.ms-excel.sheet.binary.macroEnabled.12",  # .xlsb
        # Open/Libre Office
        "application/vnd.oasis.opendocument.text",  # .odt
        "application/vnd.oasis.opendocument.spreadsheet",  # .ods
        "application/vnd.oasis.opendocument.presentation",  # .odp
        # Text formats
        "text/html",
        "text/markdown",
        "text/plain",  # .txt
        "text/rtf",  # .rtf
        "application/rtf",  # .rtf
        "text/csv",  # .csv
        "text/tab-separated-values",  # .tsv
        "application/xml",  # .xml
        "application/epub+zip",  # .epub
        # Images
        "image/jpeg",  # .jpg, .jpeg
        "image/png",  # .png
        "image/gif",  # .gif
        "image/bmp",  # .bmp
        "image/svg+xml",  # .svg
        "image/tiff",  # .tiff
        "image/webp",  # .webp
        # Audio
        "audio/mpeg",  # .mp3
        "audio/mp4",  # .mp4 audio
        "audio/wav",  # .wav
        "audio/webm",  # .webm audio
        "audio/m4a",  # .m4a
    }

    def __init__(
        self,
        languages: list[SupportedLanguage] | None = None,
        *,
        page_range: PageRangeString | None = None,
        api_key: str | None = None,
        adaptive_long_table: bool = True,
        parse_mode: LlamaParseMode = "parse_page_with_llm",
        tier: LlamaParseTier | None = None,
        skip_diagonal_text: bool = False,
        disable_ocr: bool = False,
        continuous_mode: bool = True,
        html_tables: bool = False,
    ) -> None:
        """Initialize the LlamaParse converter.

        Args:
            languages: List of supported languages
            page_range: Page range(s) to extract, like "1-5,7-10" (1-based)
            api_key: LlamaParse API key, defaults to LLAMAPARSE_API_KEY env var
            adaptive_long_table: Whether to use adaptive long table
            parse_mode: Legacy parse mode, used when no tier is set
            tier: Parsing tier (cost_effective, agentic, agentic_plus); takes
                precedence over parse_mode
            skip_diagonal_text: Whether to skip diagonal text
            disable_ocr: Whether to disable OCR for images
            continuous_mode: Merge tables spanning pages (only supported with a tier;
                ignored for legacy parse modes, which the API rejects it with)
            html_tables: Whether to output HTML tables instead of markdown
        """
        super().__init__(languages=languages, page_range=page_range)
        self.api_key = api_key or get_api_key("LLAMAPARSE_API_KEY")
        # LlamaParse has its own code for (simplified) Chinese.
        codes = ["ch_sim" if language == "zh" else language for language in self.languages or []]
        self.language = codes[0] if codes else None
        self.adaptive_long_table = adaptive_long_table
        self.parse_mode = parse_mode
        self.tier = tier
        self.skip_diagonal_text = skip_diagonal_text
        self.disable_ocr = disable_ocr
        self.continuous_mode = continuous_mode
        self.html_tables = html_tables

    @property
    def price_per_page(self) -> float:
        """Price per page in USD."""
        return 0.0045

    def _convert_sync(self, data: BytesIO, mime_type: MimeType) -> ConverterResult:
        """Convert a document using LlamaParse.

        LlamaParse requires a file path, so we write to a temporary file.
        """
        from llama_parse import LlamaParse, ResultType

        # LlamaParse needs a file path, so use temp file
        tmp = self._write_temp_file(data, mime_type)
        try:
            mode_options: dict[str, Any]
            if self.tier is not None:
                # Tier-based jobs require a version; cross-page table merging
                # replaced the former continuous mode.
                mode_options = {
                    "tier": self.tier,
                    "version": "latest",
                    "merge_tables_across_pages_in_markdown": self.continuous_mode,
                }
            else:
                # The API rejects continuous_mode together with legacy parse modes.
                mode_options = {"parse_mode": self.parse_mode}
            parser = LlamaParse(
                api_key=self.api_key,
                result_type=ResultType.MD,
                language=self.language,
                adaptive_long_table=self.adaptive_long_table,
                # LlamaParse's target_pages are 0-based.
                target_pages=shift_page_range(self.page_range, -1) if self.page_range else None,
                skip_diagonal_text=self.skip_diagonal_text,
                disable_ocr=self.disable_ocr,
                output_tables_as_HTML=self.html_tables,
                **mode_options,
            )
            result = parser.get_json_result(tmp.name)
            if not result:
                # llama_parse logs API errors and returns an empty list instead of raising.
                msg = "LlamaParse returned no result (the API rejected the job; see logs)"
                raise ConverterError(msg)
            content_parts, images = process_response(result, self.api_key, parser.base_url)
            return ConverterResult(content="\n\n".join(content_parts), images=images)
        finally:
            tmp.close()
            pathlib.Path(tmp.name).unlink()


if __name__ == "__main__":
    import anyenv

    pdf_path = "src/docler/resources/pdf_sample.pdf"
    converter = LlamaParseConverter()
    result = anyenv.run_sync(converter.convert_file(pdf_path))
    print(result.content)
