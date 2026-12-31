"""Document converter using Docling's PDF processing."""

from io import BytesIO
from typing import TYPE_CHECKING, Any, ClassVar, cast

from docler.converters.base import ConverterResult, DocumentConverter
from docler.converters.docling_provider.utils import (
    convert_languages,
    docling_page_number_map,
    to_docling_page_range,
)
from docler.log import get_logger
from docler.markdown import Image, create_image_reference, create_page_break
from docler.pdf_utils import extract_pdf_pages
from docler.utils import pil_to_bytes
from docler_config.converter_configs import DoclingConverterConfig


if TYPE_CHECKING:
    from collections.abc import Mapping

    from docling.document_converter import FormatOption
    from docling_core.types.doc.document import DoclingDocument
    from schemez import MimeType

    from docler.common_types import PageRangeString, SupportedLanguage
    from docler_config.converter_configs import DoclingEngine

logger = get_logger(__name__)


def export_docling_document(
    document: DoclingDocument,
    *,
    page_map: Mapping[int, int] | None = None,
    delim: str = "\n\n",
    indent: int = 4,
    text_width: int = -1,
    escaping_underscores: bool = True,
    strict_text: bool = False,
) -> ConverterResult:
    """Assemble per-page markdown and images from a converted DoclingDocument.

    Exports each page individually so blank or furniture-only pages still emit
    page-break markers and preserve page numbering.

    Args:
        document: Converted Docling document.
        page_map: Optional mapping from Docling page numbers to original 1-based
            document page numbers (used when non-contiguous pages were extracted).
        delim: Delimiter for markdown sections.
        indent: Indentation level for markdown sections.
        text_width: Maximum width for text in markdown sections.
        escaping_underscores: Whether to escape underscores.
        strict_text: Whether to use strict text processing.

    Returns:
        Intermediate conversion result with page-break markers and extracted images.
    """
    try:
        from docling_core.types.doc.base import ImageRefMode

        image_mode: Any = ImageRefMode.REFERENCED
    except ImportError:
        image_mode = "referenced"

    parts: list[str] = []
    for page_no in sorted(document.pages):
        original_page = page_map.get(page_no, page_no) if page_map else page_no
        marker = create_page_break(next_page=original_page, newline_separators=1)
        if not parts:
            marker = marker.lstrip()
        page_md = document.export_to_markdown(
            page_no=page_no,
            image_mode=cast("Any", image_mode),
            delim=delim,
            indent=indent,
            text_width=text_width,
            escape_underscores=escaping_underscores,
            strict_text=strict_text,
        ).strip()
        parts.append(f"{marker}{page_md}" if page_md else marker.rstrip("\n"))

    mk_content = "\n".join(parts)

    images: list[Image] = []
    for i, picture in enumerate(document.pictures):
        if not picture.image or not picture.image.pil_image:
            continue
        image_id = f"img-{i}"
        filename = f"{image_id}.png"
        mk_link = create_image_reference(image_id, filename)
        mk_content = mk_content.replace("<!-- image -->", mk_link, 1)
        content = pil_to_bytes(picture.image.pil_image, image_format="PNG")
        image = Image(id=image_id, content=content, mime_type="image/png", filename=filename)
        images.append(image)

    return ConverterResult(content=mk_content, images=images)


class DoclingConverter(DocumentConverter[DoclingConverterConfig]):
    """Document converter using Docling's processing."""

    Config = DoclingConverterConfig

    NAME = "docling"
    REQUIRED_PACKAGES: ClassVar = {"docling"}
    SUPPORTED_MIME_TYPES: ClassVar[set[str]] = {"application/pdf"}
    MAX_CONCURRENCY: ClassVar[int] = 1  # one shared, local Docling converter

    def __init__(
        self,
        languages: list[SupportedLanguage] | None = None,
        *,
        page_range: PageRangeString | None = None,
        image_scale: float = 2.0,
        delim: str = "\n\n",
        strict_text: bool = False,
        escaping_underscores: bool = True,
        indent: int = 4,
        text_width: int = -1,
        ocr_engine: DoclingEngine = "rapid_ocr",
        generate_images: bool = True,
    ) -> None:
        """Initialize the Docling converter.

        Args:
            languages: List of supported languages.
            page_range: Page range(s) to extract, like "1-5,7-10" (1-based)
            image_scale: Scale factor for image resolution (1.0 = 72 DPI).
            delim: Delimiter for markdown sections.
            strict_text: Whether to use strict text processing.
            escaping_underscores: Whether to escape underscores.
            indent: Indentation level for markdown sections.
            text_width: Maximum width for text in markdown sections.
            ocr_engine: The OCR engine to use (default rapid_ocr, installed by the docling extra).
            generate_images: Whether to extract the document's pictures as images.
        """
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            EasyOcrOptions,
            OcrMacOptions,
            PdfPipelineOptions,
            RapidOcrOptions,
            TesseractCliOcrOptions,
            TesseractOcrOptions,
        )
        from docling.document_converter import (
            DocumentConverter as DoclingDocumentConverter,
            PdfFormatOption,
        )

        super().__init__(languages=languages, page_range=page_range)
        self.image_scale = image_scale
        self.ocr_engine = ocr_engine
        self.generate_images = generate_images
        self.delim = delim
        self.strict_text = strict_text
        self.escaping_underscores = escaping_underscores
        self.indent = indent
        self.text_width = text_width

        opts: dict[
            str,
            type[
                EasyOcrOptions
                | TesseractCliOcrOptions
                | TesseractOcrOptions
                | OcrMacOptions
                | RapidOcrOptions
            ],
        ] = {
            "easy_ocr": EasyOcrOptions,
            "tesseract_cli_ocr": TesseractCliOcrOptions,
            "tesseract_ocr": TesseractOcrOptions,
            "ocr_mac": OcrMacOptions,
            "rapid_ocr": RapidOcrOptions,
        }
        # Configure pipeline options
        engine = opts.get(ocr_engine)
        assert engine
        ocr_opts = engine(lang=convert_languages(languages or ["en"], engine))
        pipeline_options = PdfPipelineOptions(
            ocr_options=ocr_opts,
            generate_picture_images=generate_images,
            images_scale=image_scale,
            generate_page_images=True,
        )
        fmt_opts: dict[InputFormat, FormatOption] = {
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
        self.converter = DoclingDocumentConverter(format_options=fmt_opts)

    def _convert_sync(self, data: BytesIO, mime_type: MimeType) -> ConverterResult:
        """Convert a PDF file using Docling.

        Args:
            data: File content as BytesIO.
            mime_type: MIME type of the file (must be PDF).

        Returns:
            Intermediate conversion result.
        """
        from docling.datamodel.settings import DEFAULT_PAGE_RANGE
        from docling_core.types.io import DocumentStream

        page_range = DEFAULT_PAGE_RANGE
        page_map: dict[int, int] | None = None
        if self.page_range:
            if docling_range := to_docling_page_range(self.page_range):
                page_range = docling_range
            else:  # Docling takes one contiguous range
                data = BytesIO(extract_pdf_pages(data.getvalue(), self.page_range))
                page_map = docling_page_number_map(self.page_range)
        source = DocumentStream(name="document.pdf", stream=data)
        doc_result = self.converter.convert(source, page_range=page_range)
        return export_docling_document(
            doc_result.document,
            page_map=page_map,
            delim=self.delim,
            indent=self.indent,
            text_width=self.text_width,
            escaping_underscores=self.escaping_underscores,
            strict_text=self.strict_text,
        )


if __name__ == "__main__":
    import anyenv

    pdf_path = "src/docler/resources/pdf_sample.pdf"
    converter = DoclingConverter()
    result = anyenv.run_sync(converter.convert_file(pdf_path))
    print(result.content)
