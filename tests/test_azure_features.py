"""Add-on capabilities of the Azure provider (fake client)."""

import io
from types import SimpleNamespace
from typing import Any, get_args

from azure.ai.documentintelligence.models import AnalyzeResult, DocumentAnalysisFeature
import pytest

from docler.converters.azure_provider import AzureConverter
from docler_config.converter_configs import AzureConfig, AzureFeatureFlag


def _sent_features(converter: AzureConverter) -> list[DocumentAnalysisFeature]:
    calls: list[dict[str, Any]] = []

    def analyze(**kwargs: Any) -> Any:
        calls.append(kwargs)
        result = AnalyzeResult({"modelId": "m", "content": "x", "pages": []})
        return SimpleNamespace(details={"operation_id": "o"}, result=lambda: result)

    converter._client = SimpleNamespace(begin_analyze_document=analyze)
    converter._convert_sync(io.BytesIO(b"x"), "application/pdf")
    return calls[0]["features"]


@pytest.mark.parametrize("flag", get_args(AzureFeatureFlag))
def test_features_of_the_config_are_sent(flag: AzureFeatureFlag):
    config = AzureConfig(endpoint="https://x.invalid", api_key="k", additional_features={flag})
    assert [f.value for f in _sent_features(config.get_provider())] == [flag]


@pytest.mark.parametrize("name", ["OCR_HIGH_RESOLUTION", "ocr_high_resolution"])
def test_member_names_are_accepted(name: Any):
    converter = AzureConverter(
        endpoint="https://x.invalid", api_key="k", additional_features={name}
    )
    assert _sent_features(converter) == [DocumentAnalysisFeature.OCR_HIGH_RESOLUTION]
