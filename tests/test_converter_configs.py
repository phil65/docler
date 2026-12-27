"""Converter configs read their own provider's env vars."""

from pydantic import TypeAdapter
from pydantic_core import PydanticUndefined
import pytest

from docler.converters.llamaparse_provider import LlamaParseConverter
from docler.processors.ai_processor import LLMProofReader
from docler_config.chunker_configs import AiChunkerConfig, ChunkerConfig
from docler_config.converter_configs import (
    AzureConfig,
    BaseConverterConfig,
    LlamaParseConfig,
    LLMConverterConfig,
    MarkItDownConfig,
)
import docler_config.processor_configs  # noqa: F401  # all config classes, with annotators
from docler_config.provider import ProviderConfig


def test_azure_config_reads_azure_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLAMAPARSE_API_KEY", "llama-key")
    monkeypatch.setenv("LLAMAPARSE_ENDPOINT", "https://llama.example")
    monkeypatch.setenv("AZURE_DOC_INTELLIGENCE_ENDPOINT", "https://azure.example")
    monkeypatch.setenv("AZURE_DOC_INTELLIGENCE_KEY", "azure-key")
    config = AzureConfig()
    assert config.endpoint == "https://azure.example"
    # AZURE_DOC_INTELLIGENCE_KEY is the converter's own fallback, never LlamaParse's key.
    assert config.api_key is None


def test_azure_config_ignores_llamaparse_env(monkeypatch: pytest.MonkeyPatch):
    for name in ("AZURE_DOC_INTELLIGENCE_ENDPOINT", "AZURE_DOC_INTELLIGENCE_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLAMAPARSE_API_KEY", "llama-key")
    monkeypatch.setenv("LLAMAPARSE_ENDPOINT", "https://llama.example")
    config = AzureConfig()
    assert config.endpoint is None
    assert config.api_key is None


def test_azure_config_explicit_values(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AZURE_DOC_INTELLIGENCE_KEY", "azure-key")
    config = AzureConfig(endpoint="https://e.example", api_key="explicit")  # ty: ignore[invalid-argument-type]
    fields = config.get_config_fields()
    assert fields["api_key"] == "explicit"
    assert fields["endpoint"] == "https://e.example"


def _config_classes(cls: type[ProviderConfig] = ProviderConfig) -> list[type[ProviderConfig]]:
    subclasses = [c for sub in cls.__subclasses__() for c in (sub, *_config_classes(sub))]
    return [c for c in subclasses if c.model_fields["type"].default is not PydanticUndefined]


@pytest.mark.parametrize("cls", _config_classes(), ids=lambda cls: cls.__name__)
def test_configs_ignore_general_env_names(
    cls: type[ProviderConfig], monkeypatch: pytest.MonkeyPatch
):
    # TYPE, MODEL, LANGUAGES, ... are common names in CI jobs and containers.
    config = cls()
    for name in cls.model_fields:
        monkeypatch.setenv(name.upper(), "something-else")
    assert cls() == config
    prefixes = [c.model_config.get("env_prefix") for c in _config_classes()]
    assert prefixes.count(cls.model_config.get("env_prefix")) == 1


def test_ai_chunker_config_default_model_is_valid():
    config = AiChunkerConfig()
    assert config.type == "ai"
    assert isinstance(config.model, str)
    validated = TypeAdapter(ChunkerConfig).validate_python({"type": "ai"})
    assert validated == config
    reader = LLMProofReader(chunker="ai")
    assert reader.chunker_config == config


def test_config_fields_are_read_with_the_prefix(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DOCLER_LLM_MODEL", "test")
    monkeypatch.setenv("DOCLER_MARKITDOWN_LANGUAGES", '["de"]')
    assert LLMConverterConfig().model == "test"
    assert MarkItDownConfig().languages == ["de"]


def test_languages_keep_their_order():
    # Azure and LlamaParse use only the first one.
    orders = (["de", "en", "fr"], ["fr", "de", "en"], ["en", "fr", "de"], ["zh", "es", "en"])
    for cls in (LlamaParseConfig, AzureConfig, MarkItDownConfig):
        for languages in orders:
            assert cls(languages=languages).get_config_fields()["languages"] == languages  # ty: ignore[invalid-argument-type]


def test_config_class_by_type():
    assert BaseConverterConfig.resolve_type("azure") is AzureConfig


def test_converter_from_config():
    config = LlamaParseConfig(api_key="key", html_tables=True)  # ty: ignore[invalid-argument-type]
    converter = LlamaParseConverter.from_config(config)
    assert isinstance(converter, LlamaParseConverter)
    assert converter.html_tables
