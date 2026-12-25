"""Aggregated document converter that delegates to appropriate converters."""

import asyncio
import copy
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from docler.converters.base import DocumentConverter
from docler.converters.registry import ConverterRegistry
from docler_config.converter_configs import AggregatedConverterConfig


if TYPE_CHECKING:
    from io import BytesIO

    from schemez import MimeType

    from docler.common_types import PageRangeString, SupportedLanguage
    from docler.converters.base import ConverterResult
    from docler.markdown import Document


class AggregatedConverter(DocumentConverter[AggregatedConverterConfig]):
    """Converter that delegates to specialized converters based on mime type.

    This converter uses a registry of specialized converters and selects
    the most appropriate one for each file type. It acts as a single entry
    point that supports all file types supported by any registered converter.
    """

    Config = AggregatedConverterConfig
    NAME = "aggregated"

    def __init__(
        self,
        languages: list[SupportedLanguage] | None = None,
        *,
        page_range: PageRangeString | None = None,
        registry: ConverterRegistry | None = None,
    ) -> None:
        """Initialize the aggregated converter.

        Args:
            languages: Languages to use for conversion
            page_range: Page range to extract.
            registry: Existing registry to use, or create a new one if None
        """
        super().__init__(languages=languages, page_range=page_range)
        self._registry = registry or ConverterRegistry.create_default(languages=languages)
        self._semaphores: WeakKeyDictionary[
            asyncio.AbstractEventLoop,
            WeakKeyDictionary[DocumentConverter, asyncio.Semaphore],
        ] = WeakKeyDictionary()

    @classmethod
    def from_config(cls, config: AggregatedConverterConfig) -> AggregatedConverter:
        """Create an AggregatedConverter instance from a configuration."""
        registry = ConverterRegistry()
        for converter_config in config.converters:
            if converter_config.page_range is None and config.page_range is not None:
                converter_config = converter_config.model_copy(
                    update={"page_range": config.page_range}
                )
            converter = converter_config.get_provider()
            registry.register(converter)
        for mime_or_ext, converter_name in config.mime_preferences.items():
            registry.set_preference(mime_or_ext, converter_name)

        return cls(page_range=config.page_range, registry=registry)

    def to_config(self) -> AggregatedConverterConfig:
        """Extract configuration from the converter instance."""
        return AggregatedConverterConfig(
            page_range=self.page_range,
            mime_preferences=dict(self._registry._preferences),
            converters=[converter.to_config() for converter in self._registry._converters],
        )

    def _get_semaphore(self, converter: DocumentConverter) -> asyncio.Semaphore:
        """Get or create a per-delegate semaphore for the active event loop."""
        loop = asyncio.get_running_loop()
        loop_sems = self._semaphores.get(loop)
        if loop_sems is None:
            loop_sems = WeakKeyDictionary()
            self._semaphores[loop] = loop_sems
        semaphore = loop_sems.get(converter)
        if semaphore is None:
            semaphore = asyncio.Semaphore(converter.MAX_CONCURRENCY)
            loop_sems[converter] = semaphore
        return semaphore

    def _prepare_delegate(self, converter: DocumentConverter) -> DocumentConverter:
        """Apply this converter's page_range when the delegate has none of its own."""
        if converter.page_range is not None or self.page_range is None:
            return converter
        delegate = copy.copy(converter)
        delegate.page_range = self.page_range
        return delegate

    def get_supported_mime_types(self) -> set[str]:
        """Get all MIME types supported by registered converters."""
        return self._registry.get_supported_mime_types()

    def supports_mime_type(self, mime_type: str) -> bool:
        """Check if any registered converter supports this MIME type."""
        return mime_type in self.get_supported_mime_types()

    def set_converter_preference(self, mime_or_extension: str, converter_name: str) -> None:
        """Set a preference for which converter to use for a specific file type.

        Args:
            mime_or_extension: MIME type ('application/pdf') or file extension ('.pdf')
            converter_name: Name of the preferred converter ('mistral')
        """
        self._registry.set_preference(mime_or_extension, converter_name)

    async def convert_content(
        self,
        content: bytes | BytesIO | str,
        mime_type: MimeType,
        *,
        source_path: str | None = None,
        title: str | None = None,
        pdf_password: str | None = None,
    ) -> Document:
        """Convert document content by delegating to the matching registered converter."""
        converter = self._registry.get_converter_by_mime(mime_type)
        if not converter:
            supported = self.get_supported_mime_types()
            msg = f"Unsupported MIME type {mime_type}. Must be one of: {supported}"
            raise ValueError(msg)

        delegate = self._prepare_delegate(converter)
        async with self._get_semaphore(converter):
            return await delegate.convert_content(
                content,
                mime_type,
                source_path=source_path,
                title=title,
                pdf_password=pdf_password,
            )

    async def _convert_async(self, data: BytesIO, mime_type: MimeType) -> ConverterResult:
        """Delegate conversion to the appropriate converter.

        Note: We need a filename/extension to select the right converter,
        but we only have BytesIO. We use the mime_type as a fallback.
        For better results, use convert_file() or pass a preference.
        """
        converter = self._registry.get_converter_by_mime(mime_type)
        if not converter:
            msg = f"No converter found for mime type: {mime_type}"
            raise ValueError(msg)

        delegate = self._prepare_delegate(converter)
        async with self._get_semaphore(converter):
            return await delegate._convert_threaded(data, mime_type)
