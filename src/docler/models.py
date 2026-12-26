"""Data models for document representation."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from docler.markdown import Document, Image, TextChunk


if TYPE_CHECKING:
    import numpy as np


ImageReferenceFormat = Literal["inline_base64", "file_paths", "keep_internal"]


class ChunkedDocument(Document):
    """Document with derived chunks.

    Extends the Document model to include chunks derived from the original content.
    """

    chunks: list[TextChunk] = Field(default_factory=list)
    """List of chunks derived from this document."""

    @classmethod
    def from_document(cls, document: Document, chunks: list[TextChunk]) -> ChunkedDocument:
        """Create a ChunkedDocument from an existing Document and its chunks.

        Args:
            document: The source document
            chunks: List of chunks derived from the document
        """
        data = {name: getattr(document, name) for name in Document.model_fields}
        # Keep the same Image instances referenced by chunks instead of copying via model_dump.
        data["images"] = list(document.images)
        data["metadata"] = dict(document.metadata)
        return cls(**data, chunks=chunks)


# TextChunk (docler.markdown) only imports Image for type checking, so pydantic cannot
# resolve the nested annotation on its own.
ChunkedDocument.model_rebuild(_types_namespace={"Image": Image, "TextChunk": TextChunk})


@dataclass
class VectorStoreInfo:
    """A single vector search result."""

    db_id: str
    name: str
    created_at: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """A single vector search result."""

    chunk_id: str
    score: float  # similarity score between 0-1
    metadata: dict[str, Any]
    text: str | None = None


@dataclass
class Vector:
    """A single vector."""

    id: str
    data: np.ndarray[Any, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


class PageDimensions(BaseModel):
    """Page dimensions in points."""

    width: float
    height: float


class PageMetadata(BaseModel):
    """PDF metadata including page count and document information."""

    page_count: int
    file_size: int
    is_encrypted: bool
    page_dimensions: list[PageDimensions]
    title: str = ""
    author: str = ""
