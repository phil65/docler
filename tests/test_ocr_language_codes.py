"""Language codes of docling's OCR engines."""

from docler.common_types import RAPID_CODES, TESSERACT_CODES


def test_rapidocr_codes():
    # Names docling's `_resolve_rapidocr` accepts without its legacy aliases (2.159)
    assert RAPID_CODES == {"en": "en", "de": "german", "fr": "french", "es": "es", "zh": "ch"}


def test_tesseract_codes_name_data_files():
    # https://tesseract-ocr.github.io/tessdoc/Data-Files-in-different-versions.html
    assert TESSERACT_CODES == {
        "en": "eng",
        "de": "deu",
        "fr": "fra",
        "es": "spa",
        "zh": "chi_sim",
    }
