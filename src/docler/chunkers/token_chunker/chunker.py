"""Token-aware text chunking implementation."""

import functools
from typing import TYPE_CHECKING, Any, ClassVar

from docler.chunkers.base import TextChunker
from docler.log import get_logger
from docler.markdown import TextChunk
from docler_config.chunker_configs import TokenAwareChunkerConfig


if TYPE_CHECKING:
    import tiktoken

    from docler.markdown import Document


logger = get_logger(__name__)


FALLBACK_ENCODING = "cl100k_base"
"""For models tiktoken doesn't know (other providers' models): an estimate."""


@functools.cache
def _encoding(model_name: str) -> tiktoken.Encoding:
    import tiktoken

    # Only the model's name of a full identifier ("openai/gpt-4", "openai:gpt-4")
    name = model_name.rsplit("/", maxsplit=1)[-1].rsplit(":", maxsplit=1)[-1]
    try:
        return tiktoken.encoding_for_model(name)
    except KeyError:
        return tiktoken.get_encoding(FALLBACK_ENCODING)


def count_tokens(text: str, model_name: str) -> int:
    """Count tokens in text using tiktoken.

    Args:
        text: Text to count tokens for (names of special tokens in it are plain text)
        model_name: Name of the model to use for tokenization calculation

    Returns:
        Number of tokens in the text
    """
    return len(_encoding(model_name).encode(text, disallowed_special=()))


class TokenAwareChunker(TextChunker[TokenAwareChunkerConfig]):
    """Chunker that splits text based on token counts rather than character lengths."""

    REQUIRED_PACKAGES: ClassVar = {"tiktoken"}
    NAME = "token-aware"
    Config = TokenAwareChunkerConfig

    def __init__(
        self,
        *,
        model: str,
        max_tokens_per_chunk: int = 4000,
        chunk_overlap_lines: int = 20,
    ) -> None:
        """Initialize token-aware chunker.

        Args:
            model: Model ID to use for tokenization calculation
            max_tokens_per_chunk: Maximum tokens per chunk (a single longer line
                becomes a chunk of its own)
            chunk_overlap_lines: Number of lines to overlap between chunks (at most
                half of the previous chunk)
        """
        super().__init__()
        self.model = model
        self.max_tokens_per_chunk = max_tokens_per_chunk
        self.chunk_overlap_lines = chunk_overlap_lines

    async def split(
        self,
        doc: Document,
        extra_metadata: dict[str, Any] | None = None,
    ) -> list[TextChunk]:
        """Split document into chunks based on token count.

        Args:
            doc: Document to split
            extra_metadata: Additional metadata to include in chunks

        Returns:
            List of text chunks
        """
        lines = doc.content.splitlines()
        chunks: list[TextChunk] = []
        chunk_index = 0
        start_idx = 0
        meta = extra_metadata or {}

        # Process until we've gone through all lines
        while start_idx < len(lines):
            # Start with up to 100 lines, halved while they exceed the token limit
            # (a single line over the limit still becomes a chunk of its own).
            end_idx = min(start_idx + 100, len(lines))
            current_chunk = "\n".join(lines[start_idx:end_idx])
            token_count = count_tokens(current_chunk, self.model)
            while token_count > self.max_tokens_per_chunk and end_idx - start_idx > 1:
                end_idx = start_idx + (end_idx - start_idx) // 2
                current_chunk = "\n".join(lines[start_idx:end_idx])
                token_count = count_tokens(current_chunk, self.model)

            # Keep adding lines while the chunk stays within the token limit
            while end_idx < len(lines):
                candidate = "\n".join(lines[start_idx : end_idx + 1])
                candidate_count = count_tokens(candidate, self.model)
                if candidate_count > self.max_tokens_per_chunk:
                    break
                end_idx += 1
                current_chunk, token_count = candidate, candidate_count

            # Find images relevant to this chunk
            chunk_images = [
                img for img in doc.images if img.filename and img.filename in current_chunk
            ]

            # Create the chunk with appropriate metadata
            chunk_metadata = {
                **meta,
                "token_count": token_count,
                "line_range": (start_idx + 1, end_idx),  # 1-based line numbers
                "start_line": start_idx + 1,
                "end_line": end_idx,
            }

            chunk = TextChunk(
                content=current_chunk,
                source_doc_id=doc.source_path or "",
                chunk_index=chunk_index,
                images=chunk_images,
                metadata=chunk_metadata,
            )

            chunks.append(chunk)
            chunk_index += 1

            # The chunk reached the end: an overlap-only chunk would just repeat it.
            if end_idx >= len(lines):
                break
            # Move to the next chunk with overlap, at most half a chunk, so it advances.
            overlap = min(self.chunk_overlap_lines, (end_idx - start_idx) // 2)
            start_idx = end_idx - overlap

        return chunks


if __name__ == "__main__":
    import asyncio

    from docler.markdown import Document

    async def main() -> None:
        # Example usage
        doc = Document(
            source_path="example.txt",
            content="This is a test document.\nIt has multiple lines.\n" * 100,
        )
        chunker = TokenAwareChunker(model="gpt-4")
        chunks = await chunker.split(doc)
        print(f"Split into {len(chunks)} chunks")
        for i, chunk in enumerate(chunks):
            print(
                f"Chunk {i}: {chunk.metadata['token_count']} tokens, "
                f"Lines {chunk.metadata['start_line']}-{chunk.metadata['end_line']}"
            )

    asyncio.run(main())
