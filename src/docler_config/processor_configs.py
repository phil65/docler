"""Configuration models for document processors."""

from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import Field
from pydantic_settings import SettingsConfigDict
from schemez import ModelIdentifier  # noqa: TC002

from docler_config.chunker_configs import ChunkerConfig  # noqa: TC001
from docler_config.provider import ProviderConfig


if TYPE_CHECKING:
    from docler.processors.base import DocumentProcessor


DEFAULT_PROOF_READER_MODEL = "google-gla:gemini-3.8-flash"

DEFAULT_PROOF_READER_SYSTEM_PROMPT = """\
You are a professional OCR proof-reader. Your task is to correct OCR errors
in the provided text, focusing especially on fixing misrecognized characters,
merged/split words, and formatting issues. Generate corrections only for lines
that need fixing.
"""

DEFAULT_PROOF_READER_PROMPT_TEMPLATE = """\
Proofread the following text and provide corrections for OCR errors.
For each line that needs correction, provide:

LINE_NUMBER: corrected text

Only include lines that need correction. Do not include lines that are correct.
Here is the text with line numbers:

{chunk_text}
"""


class BaseProcessorConfig(ProviderConfig):
    """Base configuration for document processors."""


class LLMProofReaderConfig(BaseProcessorConfig):
    """Configuration for LLM-based proof reader that improves OCR output."""

    type: Literal["llm_proof_reader"] = Field(default="llm_proof_reader", init=False)
    """Type discriminator for LLM proof reader."""

    model: ModelIdentifier = DEFAULT_PROOF_READER_MODEL
    """LLM model to use for proof reading."""

    system_prompt: str = DEFAULT_PROOF_READER_SYSTEM_PROMPT
    """System prompt for the proof reading task."""

    prompt_template: str = DEFAULT_PROOF_READER_PROMPT_TEMPLATE
    """Template for the proof reading prompt."""

    chunker: ChunkerConfig | None = None
    """Optional chunker configuration. If None, processes entire document at once."""

    include_diffs: bool = True
    """Whether to include diffs in metadata."""

    add_metadata_only: bool = False
    """If True, only add metadata without modifying content."""

    model_config = SettingsConfigDict(env_prefix="DOCLER_PROOF_READER_")

    def get_provider(self) -> DocumentProcessor[Any]:
        """Get the processor instance."""
        from docler.processors.ai_processor import LLMProofReader

        fields = self.get_config_fields()
        fields["chunker"] = self.chunker  # as a config: the dump turns it into a dict
        return LLMProofReader(**fields)


# Union type for processor configs
ProcessorConfig = Annotated[
    LLMProofReaderConfig,
    Field(discriminator="type"),
]
