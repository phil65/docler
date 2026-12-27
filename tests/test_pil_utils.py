"""Encoding Pillow images keeps native formats and preserves transparency."""

from io import BytesIO

import pytest

from docler.utils import pil_to_bytes


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "LA", "P"])
def test_formatless_image_is_encoded_as_png(mode: str):
    pil = pytest.importorskip("PIL.Image")
    image = pil.new(mode, (2, 2))

    with pil.open(BytesIO(pil_to_bytes(image))) as decoded:
        assert decoded.format == "PNG"
        assert decoded.mode == mode


def test_image_with_native_format_keeps_that_format():
    pil = pytest.importorskip("PIL.Image")
    jpeg = BytesIO()
    pil.new("RGB", (2, 2)).save(jpeg, format="JPEG")

    with pil.open(jpeg) as image, pil.open(BytesIO(pil_to_bytes(image))) as decoded:
        assert decoded.format == "JPEG"
