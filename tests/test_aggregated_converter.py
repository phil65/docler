"""Tests for AggregatedConverter delegation: page_range, concurrency and pricing."""

import threading
import time
from typing import TYPE_CHECKING, ClassVar

from docler.converters.aggregated_converter import AggregatedConverter
from docler.converters.base import ConverterResult, DocumentConverter
from docler.converters.registry import ConverterRegistry
from docler.markdown import create_page_break
from docler_config.converter_configs import AggregatedConverterConfig


if TYPE_CHECKING:
    from io import BytesIO
    from pathlib import Path

    from schemez import MimeType


def _make_fake_converter(
    name: str,
    mime_types: set[str],
    *,
    max_concurrency: int = 1,
    price: float | None = 0.01,
    delay: float = 0.0,
) -> tuple[DocumentConverter, list[int]]:
    lock = threading.Lock()
    state = {"running": 0, "peak": 0}
    peaks: list[int] = []

    class FakeDelegate(DocumentConverter):
        NAME = name
        MAX_CONCURRENCY: ClassVar[int] = max_concurrency
        REQUIRED_PACKAGES: ClassVar[set[str]] = {"_nonexistent_test_pkg_"}
        SUPPORTED_MIME_TYPES: ClassVar[set[str]] = mime_types

        @property
        def price_per_page(self) -> float | None:
            return price

        def _convert_sync(self, data: BytesIO, mime_type: MimeType) -> ConverterResult:
            with lock:
                state["running"] += 1
                state["peak"] = max(state["peak"], state["running"])
            if delay:
                time.sleep(delay)
            with lock:
                state["running"] -= 1
                peaks.append(state["peak"])
            content = f"{create_page_break(1)}page_range={self.page_range}"
            return ConverterResult(content=content)

    # Keep global registry clean of test-only converter classes.
    DocumentConverter.registry.pop(name, None)
    return FakeDelegate(), peaks


async def test_aggregated_forwards_page_range_and_price():
    price = 0.02
    delegate, _ = _make_fake_converter("fake_price_test", {"text/plain"}, price=price)
    registry = ConverterRegistry()
    registry.register(delegate)
    agg = AggregatedConverter(page_range="1-2", registry=registry)

    doc = await agg.convert_content(b"hello", "text/plain")

    assert "page_range=1-2" in doc.content
    assert delegate.page_range is None  # original delegate is not mutated
    assert doc.metadata["price_per_page_usd"] == price
    assert doc.metadata["pages_processed"] == 1
    assert doc.metadata["conversion_cost_usd"] == price


async def test_aggregated_delegate_own_page_range_takes_precedence():
    delegate, _ = _make_fake_converter("fake_own_range_test", {"text/plain"})
    delegate.page_range = "3-4"
    registry = ConverterRegistry()
    registry.register(delegate)
    agg = AggregatedConverter(page_range="1-2", registry=registry)

    doc = await agg.convert_content(b"hello", "text/plain")

    assert "page_range=3-4" in doc.content


async def test_aggregated_respects_delegate_max_concurrency(tmp_path: Path):
    delegate, peaks = _make_fake_converter(
        "fake_serial_test",
        {"text/plain"},
        max_concurrency=1,
        delay=0.03,
    )
    registry = ConverterRegistry()
    registry.register(delegate)
    agg = AggregatedConverter(registry=registry)

    files = [tmp_path / f"{i}.txt" for i in range(6)]
    for f in files:
        f.write_text("hello")

    docs = await agg.convert_files(files)

    assert len(docs) == len(files)
    assert max(peaks) == 1


def test_aggregated_from_config_propagates_page_range():
    cfg = AggregatedConverterConfig(
        page_range="1-2",
        converters=[
            {"type": "upstage", "api_key": "k"},  # ty: ignore[invalid-argument-type]
            {"type": "upstage", "api_key": "k", "page_range": "5-6"},  # ty: ignore[invalid-argument-type]
        ],
    )
    provider = AggregatedConverter.from_config(cfg)

    assert provider.page_range == "1-2"
    assert provider._registry._converters[0].page_range == "1-2"
    assert provider._registry._converters[1].page_range == "5-6"
    # Original config is not mutated.
    assert cfg.converters[0].page_range is None
