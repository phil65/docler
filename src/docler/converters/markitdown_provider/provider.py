"""Document converter using MarkItDown."""

import base64
from io import BytesIO
import mimetypes
import re
from typing import TYPE_CHECKING, ClassVar

from docler.converters.base import ConverterResult, DocumentConverter
from docler.log import get_logger
from docler.markdown import Image, create_image_reference, create_page_break
from docler.pdf_utils import extract_pdf_pages
from docler_config.converter_configs import MarkItDownConfig


if TYPE_CHECKING:
    from re import Match

    from schemez import MimeType

    from docler.common_types import PageRangeString, SupportedLanguage


logger = get_logger(__name__)

# The alt text can have [brackets], and a title can follow the URL. Every part ends at the next
# "[" or "!": matching stays linear for text with many "![".
EMBEDDED_IMAGE = re.compile(
    r"!\[((?:[^\[\]]|\[[^\[\]]*\])*)\]"
    r"\((?i:data):((?i:image)/([\w.+-]+))(?:;[\w.=-]+)*;(?i:base64),([\w+/=-]+)(?:\s+\"[^\"\[]*\")?\)"
)


def extract_images(markdown: str) -> tuple[str, list[Image]]:
    """Move images embedded as data URLs out of the markdown and link them by file name."""
    images: list[Image] = []

    def extract(match: Match[str]) -> str:
        alt_text, mime_type, subtype, data = match.groups()
        image_id = f"img-{len(images)}"
        filename = f"{image_id}.{subtype.lower().split('+')[0].removeprefix('x-')}"
        try:
            image = Image(
                id=image_id,
                content=base64.b64decode(data),
                mime_type=mime_type.lower(),
                filename=filename,
                description=alt_text or None,
            )
        except ValueError:  # not an image we can store: leave it as it is
            return match[0]
        images.append(image)
        return create_image_reference(image_id, filename)

    return EMBEDDED_IMAGE.sub(extract, markdown), images


class MarkItDownConverter(DocumentConverter[MarkItDownConfig]):
    """Document converter using MarkItDown."""

    Config = MarkItDownConfig

    NAME = "markitdown"
    REQUIRED_PACKAGES: ClassVar = {"markitdown"}
    SUPPORTED_MIME_TYPES: ClassVar[set[str]] = {
        "application/pdf",
        # Office documents
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",  # .docx
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",  # .pptx
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",  # .xlsx
        "application/vnd.ms-excel",  # .xls
        # Ebooks and markup
        "application/epub+zip",
        "text/html",
        "text/x-org",
        "text/markdown",
        "text/plain",
        "text/csv",
        "text/x-rst",
        "text/org",
    }
    """What markitdown converts by itself: it has no OCR, images need an LLM client."""

    SUPPORTED_PROTOCOLS: ClassVar[set[str]] = {"", "file", "http", "https"}

    def __init__(
        self,
        languages: list[SupportedLanguage] | None = None,
        page_range: PageRangeString | None = None,
    ) -> None:
        """Initialize the MarkItDown converter.

        Args:
            languages: List of supported languages.
            page_range: Page range(s) to extract, like "1-5,7-10" (1-based)
        """
        from markitdown import MarkItDown

        super().__init__(languages=languages, page_range=page_range)
        self.converter = MarkItDown()

    def _convert_sync(self, data: BytesIO, mime_type: MimeType) -> ConverterResult:
        """Convert a file using MarkItDown.

        Args:
            data: File content as BytesIO.
            mime_type: MIME type of the file.

        Returns:
            Intermediate conversion result.

        Raises:
            ValueError: If conversion fails.
        """
        from markitdown import StreamInfo

        # Without a hint markitdown guesses the type from the bytes alone.
        extension = mimetypes.guess_extension(mime_type)
        stream_info = StreamInfo(mimetype=mime_type, extension=extension)
        try:
            if mime_type == "application/pdf" and self.page_range:
                # For PDFs with page range, extract specific pages
                pdf_data = data.read()
                extracted_bytes = extract_pdf_pages(pdf_data, self.page_range)
                buffer = BytesIO(extracted_bytes)
                result = self.converter.convert(buffer, stream_info=stream_info)
            else:
                # For other files or full PDFs, use regular conversion
                result = self.converter.convert(data, stream_info=stream_info, keep_data_uris=True)
            if result is None:
                # markitdown < 0.1 (which resolves on Python 3.15) can't convert streams
                msg = "markitdown returned no result (markitdown >= 0.1 is needed)"
                raise ValueError(msg)  # noqa: TRY301

            def replace_slide_marker(match: Match[str]) -> str:
                slide_num = match.group(1) if match.groups() else "?"
                try:
                    page_num = int(slide_num)
                except ValueError:
                    page_num = 1
                return create_page_break(next_page=page_num)

            slide_pattern = r"<!-- Slide number:\s*(\d+)\s*-->"
            markdown = re.sub(slide_pattern, replace_slide_marker, result.text_content)

            markdown, images = extract_images(markdown)

            return ConverterResult(content=markdown, images=images, title=result.title)

        except Exception as e:
            msg = f"Failed to convert file: {e}"
            self.logger.exception(msg)
            raise ValueError(msg) from e


if __name__ == "__main__":
    import anyenv

    pdf_path = "src/docler/resources/pdf_sample.pdf"
    converter = MarkItDownConverter()
    result = anyenv.run_sync(converter.convert_file(pdf_path))
    print(result.content)
