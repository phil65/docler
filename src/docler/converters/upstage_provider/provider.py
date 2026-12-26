"""Document converter using Upstage's Document AI API."""

import base64
from collections import defaultdict
import re
from typing import TYPE_CHECKING, Any, ClassVar

from docler.converters.base import ConverterResult, DocumentConverter
from docler.markdown import Image, create_image_reference, create_page_break
from docler.mime_types import guess_extension
from docler.pdf_utils import extract_pdf_pages, parse_page_range
from docler.utils import get_api_key
from docler_config.converter_configs import UPSTAGE_BASE_URL, UpstageConfig


if TYPE_CHECKING:
    from io import BytesIO

    from schemez import MimeType

    from docler.common_types import PageRangeString, SupportedLanguage
    from docler_config.converter_configs import UpstageCategory, UpstageOCRType


# API endpoints
DOCUMENT_PARSE_BASE_URL = UPSTAGE_BASE_URL
DOCUMENT_PARSE_DEFAULT_MODEL = "document-parse"
IMAGE_PLACEHOLDER = "![image](/image/placeholder)"
"""Stands for the image of a figure or chart in the markdown (not of a table or paragraph)."""


# https://console.upstage.ai/api/document-digitization/document-parsing


class UpstageConverter(DocumentConverter[UpstageConfig]):
    """Document converter using Upstage's Document AI API."""

    Config = UpstageConfig

    NAME = "upstage"
    REQUIRED_PACKAGES: ClassVar = {"httpx2"}
    SUPPORTED_MIME_TYPES: ClassVar[set[str]] = {
        "application/pdf",
        "image/jpeg",
        "image/png",
        "image/tiff",
        "application/msword",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }

    def __init__(
        self,
        languages: list[SupportedLanguage] | None = None,
        *,
        page_range: PageRangeString | None = None,
        api_key: str | None = None,
        base_url: str = DOCUMENT_PARSE_BASE_URL,
        model: str = DOCUMENT_PARSE_DEFAULT_MODEL,
        ocr: UpstageOCRType = "auto",
        chart_recognition: bool = True,
        align_orientation: bool = False,
        base64_categories: set[UpstageCategory] | None = None,
    ) -> None:
        """Initialize the Upstage converter.

        Args:
            languages: List of supported languages (currently unused by Upstage API)
            page_range: Page range(s) to extract, like "1-5,7-10" (1-based; PDFs only)
            api_key: Upstage API key (falls back to UPSTAGE_API_KEY env var)
            base_url: API endpoint URL
            model: Model name for document parsing
            ocr: OCR mode ('auto' or 'force')
            chart_recognition: Whether to convert charts to tables.
            align_orientation: Whether to automatically detect and correct the orientation
            base64_categories: Element categories to extract as images. Only figures and
                charts are linked in the markdown.
        """
        super().__init__(languages=languages, page_range=page_range)
        self.api_key = api_key or get_api_key("UPSTAGE_API_KEY")
        self.base_url = base_url
        self.model = model
        self.ocr = ocr
        self.base64_categories = base64_categories or {"figure", "chart"}
        self.chart_recognition = chart_recognition
        self.align_orientation = align_orientation

    @property
    def price_per_page(self) -> float:
        """Price per page in USD."""
        return 0.01

    def _convert_sync(self, data: BytesIO, mime_type: MimeType) -> ConverterResult:
        """Convert a document using Upstage's Document AI API.

        Args:
            data: File content as BytesIO.
            mime_type: MIME type of the file.

        Returns:
            Intermediate conversion result with extracted text, images, and page break markers.

        Raises:
            ValueError: If conversion fails or response is malformed.
        """
        file_content = data.read()
        page_numbers: list[int] = []  # of the sent pages in the document, if it was cut
        if self.page_range is not None:
            if mime_type == "application/pdf":
                file_content = extract_pdf_pages(file_content, self.page_range)
                page_numbers = sorted(parse_page_range(self.page_range)) if self.page_range else []
            else:
                msg = "page_range only applies to PDFs; converting all of %s"
                self.logger.warning(msg, mime_type)
        headers = {"Authorization": f"Bearer {self.api_key}"}
        # Use a generic filename since we don't have path info
        ext = guess_extension(mime_type) or f".{mime_type.split('/')[-1]}"
        filename = f"document{ext}"
        files = {"document": (filename, file_content, mime_type)}
        form_data = {
            "ocr": self.ocr,
            "model": self.model,
            "output_formats": "['markdown']",
            "base64_encoding": str(list(self.base64_categories)),
            "chart_recognition": self.chart_recognition,
            "align_orientation": self.align_orientation,
        }

        try:
            import httpx2

            # Download the image
            with httpx2.Client(follow_redirects=True) as client:
                response = client.post(
                    self.base_url,
                    headers=headers,
                    files=files,
                    data=form_data,
                    timeout=300,
                )
                response.raise_for_status()
                result = response.json()

        except httpx2.HTTPStatusError as e:
            # Include the API's explanation (e.g. suspended key, invalid model).
            msg = f"Upstage API error {e.response.status_code}: {e.response.text[:500]}"
            raise ValueError(msg) from e
        except httpx2.HTTPError as e:
            msg = f"Upstage API error: {e}"
            raise ValueError(msg) from e
        except Exception as e:
            msg = f"Failed to convert document via Upstage API: {e}"
            self.logger.exception(msg)
            raise ValueError(msg) from e

        content_data = result.get("content", {})
        initial_markdown = content_data.get("markdown")
        if not initial_markdown:
            msg = "No content found in Upstage API response."
            raise ValueError(msg)

        elements = result.get("elements", [])
        max_page = result.get("usage", {}).get("pages", 0)

        # Start with the marker of the first page
        first_page = page_numbers[0] if page_numbers else 1
        first_page_marker = create_page_break(next_page=first_page, newline_separators=1).lstrip()
        modified_markdown = first_page_marker + initial_markdown.lstrip()

        if max_page > 1 and elements:
            elements_by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for element in elements:
                page_num = element.get("page")
                if page_num is not None:
                    elements_by_page[page_num].append(element)

            for page_elements in elements_by_page.values():
                page_elements.sort(key=lambda x: x.get("id", 0))

            insertion_offset = len(first_page_marker)  # Search after the page 1 marker
            for page_num in range(1, max_page + 1):
                page_elements = elements_by_page.get(page_num)
                if not page_elements:
                    continue

                page_break_inserted = page_num == 1
                has_non_empty = False
                for elem in page_elements:
                    elem_md = elem.get("content", {}).get("markdown", "")
                    if not elem_md:
                        continue
                    has_non_empty = True
                    found_index = modified_markdown.find(elem_md, insertion_offset)
                    if found_index == -1 and insertion_offset == len(first_page_marker):
                        stripped_md = elem_md.lstrip()
                        if stripped_md:
                            found_index = modified_markdown.find(stripped_md, insertion_offset)
                            elem_md = stripped_md
                    if found_index == -1:
                        continue

                    if not page_break_inserted:
                        next_page = (
                            page_numbers[page_num - 1]
                            if page_num <= len(page_numbers)
                            else page_num
                        )
                        marker = create_page_break(next_page=next_page, newline_separators=1)
                        modified_markdown = (
                            modified_markdown[:found_index]
                            + marker
                            + modified_markdown[found_index:]
                        )
                        insertion_offset = found_index + len(marker) + len(elem_md)
                        page_break_inserted = True
                    else:
                        insertion_offset = found_index + len(elem_md)

                if not page_break_inserted:
                    if not has_non_empty:
                        msg = "Could not find non-empty element md anchor for page %d"
                    else:
                        msg = "Could not find insertion point for page break before page %d"
                    self.logger.warning(msg, page_num)

        images: list[Image] = []
        image_counter = 0
        links: list[str] = []  # what to put for each placeholder in the markdown

        for element in elements:
            category = element.get("category")
            base64_data = element.get("base64_encoding")
            placeholders = element.get("content", {}).get("markdown", "").count(IMAGE_PLACEHOLDER)
            links += [IMAGE_PLACEHOLDER] * placeholders

            if category in self.base64_categories and base64_data:
                image_id = f"img-{image_counter}"
                image_counter += 1

                if base64_data.startswith("data:image/"):
                    mime_parts = base64_data.split(";")[0].split(":")
                    img_mime_type = mime_parts[1] if len(mime_parts) > 1 else "image/png"
                    img_data = base64_data.split(",", 1)[1]  # Get data after comma
                else:
                    img_mime_type = "image/png"
                    img_data = base64_data  # Assume it's pure base64

                img_bytes = base64.b64decode(img_data)
                img_ext = img_mime_type.split("/")[-1]
                # Handle potential complex mime types like 'svg+xml'
                img_ext = img_ext.split("+")[0]
                img_filename = f"{image_id}.{img_ext}"

                image = Image(
                    id=image_id,
                    content=img_bytes,
                    mime_type=img_mime_type,
                    filename=img_filename,
                )
                images.append(image)
                if placeholders:
                    links[-placeholders] = create_image_reference(image_id, img_filename)

        following = iter(links)
        modified_markdown = re.sub(
            re.escape(IMAGE_PLACEHOLDER), lambda m: next(following, m[0]), modified_markdown
        )
        return ConverterResult(
            content=modified_markdown.strip(),
            images=images,
            metadata=result.get("metadata", {}),
        )


if __name__ == "__main__":
    import logging

    import anyenv

    logging.basicConfig(level=logging.INFO)  # Add basic logging for testing

    pdf_path = "src/docler/resources/pdf_sample.pdf"  # Adjust path if needed
    converter = UpstageConverter()
    result_doc = anyenv.run_sync(converter.convert_file(pdf_path))
    print("--- Converted Markdown ---")
    print(result_doc.content)
    print("\n--- Extracted Images ---")
    print(result_doc.images)
    print(f"\nPage Count: {result_doc.page_count}")
