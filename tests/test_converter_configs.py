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


def test_converter_to_config_and_aggregated():
    from docler import AggregatedConverter, ConverterRegistry, DoclingRemoteConverter

    remote = DoclingRemoteConverter(
        endpoint="http://docling:5001",
        ocr_engine="rapid_ocr",
        page_range="1-2",
    )
    remote_cfg = remote.to_config()
    assert remote_cfg.type == "docling_remote"
    assert str(remote_cfg.endpoint) == "http://docling:5001/"
    assert remote_cfg.ocr_engine == "rapid_ocr"
    assert remote_cfg.page_range == "1-2"

    registry = ConverterRegistry()
    registry.register(remote)
    agg_cfg = AggregatedConverter(registry=registry, page_range="1-3").to_config()
    assert agg_cfg.page_range == "1-3"
    assert agg_cfg.converters == [remote_cfg]

    cfg = LlamaParseConfig(api_key="key", html_tables=True, tier="agentic")  # ty: ignore[invalid-argument-type]
    llama = LlamaParseConverter.from_config(cfg)
    assert llama.to_config() == cfg

    # Mutations after from_config() must be reflected by to_config().
    llama.html_tables = False
    llama.page_range = None
    llama.tier = None
    llama.languages = None
    updated = llama.to_config()
    assert updated.html_tables is False
    assert updated.page_range is None
    assert updated.tier is None
    assert updated.languages == LlamaParseConfig().languages
