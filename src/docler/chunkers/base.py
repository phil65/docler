"""Base classes for text chunking implementations."""

from abc import ABC, abstractmethod
import json
from typing import TYPE_CHECKING, Any, overload

from pydantic import BaseModel

from docler.markdown import Document, create_chunk_boundary
from docler.models import ChunkedDocument
from docler.provider import BaseProvider


if TYPE_CHECKING:
    from docler.markdown import TextChunk


class TextChunker[TConfig: BaseModel](BaseProvider[TConfig], ABC):
    """Base class for text chunkers."""

    NAME: str

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    async def split(
        self,
        doc: Document,
        extra_metadata: dict[str, Any] | None = None,
    ) -> list[TextChunk]:
        """Split text into chunks."""
        raise NotImplementedError

    @overload
    async def chunk(
        self,
        document_or_documents: Document,
        extra_metadata: dict[str, Any] | None = None,
    ) -> ChunkedDocument: ...

    @overload
    async def chunk(
        self,
        document_or_documents: list[Document],
        extra_metadata: dict[str, Any] | None = None,
    ) -> list[ChunkedDocument]: ...

    async def chunk(
        self,
        document_or_documents: Document | list[Document],
        extra_metadata: dict[str, Any] | None = None,
    ) -> ChunkedDocument | list[ChunkedDocument]:
        """Split document(s) into chunks and return ChunkedDocument(s).

        Args:
            document_or_documents: Document or list of documents to split
            extra_metadata: Additional metadata to include in chunks

        Returns:
            ChunkedDocument or list of ChunkedDocuments containing
            both the original document(s) and their chunks
        """
        if isinstance(document_or_documents, list):
            # Process a list of documents
            results: list[ChunkedDocument] = []
            for document in document_or_documents:
                chunks = await self.split(document, extra_metadata)
                chunked_document = ChunkedDocument.from_document(document, chunks)
                results.append(chunked_document)
            return results
        # Process a single document
        document = document_or_documents
        chunks = await self.split(document, extra_metadata)
        return ChunkedDocument.from_document(document, chunks)

    async def chunk_with_boundaries(
        self,
        document: Document,
        extra_metadata: dict[str, Any] | None = None,
    ) -> Document:
        """Split document into chunks and add chunk boundary markers to content.

        This method creates a new document that contains the same content as the
        original but with chunk boundary markers inserted at the beginning of each chunk.

        Args:
            document: Document to split and mark
            extra_metadata: Additional metadata to include in chunks

        Returns:
            Document with chunk boundary markers inserted
        """
        chunks = await self.split(document, extra_metadata)
        return self.add_chunk_boundaries_to_doc(document, chunks)

    def add_chunk_boundaries_to_doc(
        self,
        doc: Document,
        chunks: list[TextChunk],
    ) -> Document:
        """Add chunk boundary comments to document content.

        This method enriches the document content with chunk boundary
        comments that mark where each chunk begins. With line positions
        (`start_line` metadata on every chunk) each boundary goes before the chunk's
        first line; otherwise only the first chunk's boundary is added, at the top.
        Metadata values that aren't JSON serializable are left out of the comments.

        Args:
            doc: Original document
            chunks: Chunks created from the document

        Returns:
            Document with chunk boundary comments inserted
        """
        if not chunks:
            return doc
        lines = doc.content.splitlines()
        if all(isinstance(c.metadata.get("start_line"), int) for c in chunks):
            ordered = sorted(chunks, key=lambda c: c.metadata["start_line"])
            starts = [max(0, c.metadata["start_line"] - 1) for c in ordered]
            content = lines[: starts[0]]
            for i, chunk in enumerate(ordered):
                content.append(_boundary(chunk))
                end = starts[i + 1] if i + 1 < len(starts) else len(lines)
                content.extend(lines[starts[i] : end])
            new_content = "\n".join(content)
        else:
            new_content = f"{_boundary(chunks[0])}\n{doc.content}"
        return Document(
            content=new_content,
            images=doc.images,
            title=doc.title,
            author=doc.author,
            created=doc.created,
            modified=doc.modified,
            source_path=doc.source_path,
            mime_type=doc.mime_type,
            metadata=doc.metadata,
        )


_POSITION_KEYS = frozenset({"start_line", "end_line", "line_range", "keywords", "token_count"})


def _boundary(chunk: TextChunk) -> str:
    """The boundary comment of a chunk, with its JSON-serializable metadata."""
    extra: dict[str, Any] = {}
    for key, value in chunk.metadata.items():
        if key in _POSITION_KEYS:
            continue
        try:
            json.dumps(value)
        except TypeError, ValueError:
            continue
        extra[key] = value
    keywords = chunk.metadata.get("keywords")
    return create_chunk_boundary(chunk_id=chunk.chunk_index, keywords=keywords, extra_data=extra)
