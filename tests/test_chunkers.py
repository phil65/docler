"""Tests for the markdown chunker."""

import random

import pytest

from docler.chunkers.markdown_chunker import MarkdownChunker
from docler.markdown import Document, Image, create_page_break


MIME = "image/png"


@pytest.fixture
def sample_images() -> list[Image]:
    """Create sample images for testing."""
    return [
        Image(id="img1", content=b"fake-image-1", mime_type=MIME, filename="image1.png"),
        Image(id="img2", content=b"fake-image-2", mime_type=MIME, filename="image2.png"),
        Image(id="img3", content=b"fake-image-3", mime_type=MIME, filename="image3.png"),
    ]


@pytest.fixture
def markdown_with_images(sample_images: list[Image]) -> Document:
    """Create a markdown document with image references."""
    content = """# Section 1

This is some text with an image:
![img1](image1.png)
More text here.

## Subsection

Another image here:
![img2](image2.png)

# Section 2

Final section with the last image:
![img3](image3.png)
"""
    return Document(
        content=content,
        images=sample_images,
        source_path="test.md",
    )


@pytest.fixture
def long_markdown_with_images(sample_images: list[Image]) -> Document:
    """Create a long markdown document to test size-based splitting."""
    # Create content that exceeds max_chunk_size but contains images
    content = (
        "# Long Section\n\n"
        + "Text " * 200  # Some text before image
        + "\n![img1](image1.png)\n"
        + "Text " * 200  # Text between images
        + "\n![img2](image2.png)\n"
        + "Text " * 200  # More text
        + "\n![img3](image3.png)\n"
        + "Text " * 200  # Final text
    )
    return Document(content=content, images=sample_images, source_path="test.md")


async def test_header_based_image_splitting(markdown_with_images: Document):
    """Test that images stay with their relevant sections in header-based splitting."""
    chunker = MarkdownChunker()
    chunks = await chunker.split(markdown_with_images)

    # We expect 3 chunks based on the headers
    assert len(chunks) == 3  # noqa: PLR2004

    # First chunk should contain image1
    assert len(chunks[0].images) == 1
    assert chunks[0].images[0].id == "img1"
    assert "![img1](image1.png)" in chunks[0].content

    # Second chunk (subsection) should contain image2
    assert len(chunks[1].images) == 1
    assert chunks[1].images[0].id == "img2"
    assert "![img2](image2.png)" in chunks[1].content

    # Third chunk should contain image3
    assert len(chunks[2].images) == 1
    assert chunks[2].images[0].id == "img3"
    assert "![img3](image3.png)" in chunks[2].content


async def test_size_based_image_splitting(long_markdown_with_images: Document):
    """Test that images are handled correctly in size-based splitting."""
    # Use smaller chunk size to force size-based splitting
    chunker = MarkdownChunker(max_chunk_size=500)
    chunks = await chunker.split(long_markdown_with_images)

    # Verify that images appear in appropriate chunks
    for chunk in chunks:
        # Each chunk should only contain the images referenced within its text
        for image in chunk.images:
            ref = f"![{image.id}]({image.filename})"
            assert ref in chunk.content, f"Image reference {ref} not found in chunk"


async def test_headerless_content_with_images():
    """Test handling of content without headers but with images."""
    content = (
        "This is a document without headers.\n"
        "It contains an image here:\n"
        "![img1](image1.png)\n"
        "And some more text...\n"
        "And another image:\n"
        "![img2](image2.png)"
    )

    images = [
        Image(id="img1", content=b"test1", mime_type=MIME, filename="image1.png"),
        Image(id="img2", content=b"test2", mime_type=MIME, filename="image2.png"),
    ]

    doc = Document(content=content, images=images, source_path="test.md")
    chunker = MarkdownChunker(max_chunk_size=100)  # Small size to force splitting
    chunks = await chunker.split(doc)

    # Verify that each image appears in the correct chunk
    for chunk in chunks:
        for image in chunk.images:
            ref = f"![{image.id}]({image.filename})"
            assert ref in chunk.content, f"Image reference {ref} not found in chunk"


async def test_image_metadata_preservation():
    """Test that image metadata is preserved correctly in chunks."""
    content = """\
# Section with image
![test](test.png)
Some text here.
"""
    image = Image(id="test", content=b"test-content", mime_type=MIME, filename="test.png")

    doc = Document(content=content, images=[image], source_path="test.md")
    chunker = MarkdownChunker()
    chunks = await chunker.split(doc)

    # Verify image properties are preserved
    assert len(chunks) == 1
    assert len(chunks[0].images) == 1
    chunk_image = chunks[0].images[0]
    assert chunk_image.id == image.id
    assert chunk_image.content == image.content
    assert chunk_image.mime_type == image.mime_type
    assert chunk_image.filename == image.filename


async def test_chunk_returns_chunked_document(markdown_with_images: Document):
    """chunk() wraps the chunks in a ChunkedDocument."""
    chunked = await MarkdownChunker().chunk(markdown_with_images)
    assert chunked.content == markdown_with_images.content
    assert chunked.chunks
    assert chunked.chunks[0].images


def test_overlap_not_smaller_than_chunk_size_is_rejected():
    # The size-based split advanced by max_chunk_size - chunk_overlap: 0 looped forever.
    from pydantic import ValidationError

    from docler_config.chunker_configs import MarkdownChunkerConfig

    with pytest.raises(ValidationError, match="chunk_overlap"):
        MarkdownChunkerConfig(max_chunk_size=200)  # default overlap: 200
    with pytest.raises(ValueError, match="chunk_overlap"):
        MarkdownChunker(max_chunk_size=50, chunk_overlap=50)


async def test_consecutive_headers_keep_the_outer_header():
    doc = Document(content="# Title\n## Intro\ntext", source_path="x.md")
    chunks = await MarkdownChunker().split(doc)
    assert [c.metadata["header"] for c in chunks] == ["Title", "Intro"]
    assert chunks[0].content == "Title"
    assert chunks[1].content == "Intro\n\ntext"


async def test_hash_lines_in_code_fences_are_not_headers():
    content = "# Setup\n```bash\n# install it\npip install x\n```\n~~~\n# not a header\n~~~\n"
    chunks = await MarkdownChunker().split(Document(content=content, source_path="x.md"))
    assert len(chunks) == 1
    assert "# install it\npip install x\n```" in chunks[0].content
    assert "# not a header" in chunks[0].content


async def test_text_before_the_first_header_has_no_blank_prefix():
    chunks = await MarkdownChunker().split(Document(content="intro\n# A\nbody", source_path="x"))
    assert chunks[0].content == "intro"


async def test_chunks_do_not_share_metadata():
    extra = {"k": 1}
    doc = Document(content="a" * 3000, source_path="x.md")
    chunks = await MarkdownChunker(max_chunk_size=1000).split(doc, extra)
    assert len(chunks) > 1
    chunks[0].metadata["only_first"] = True
    assert "only_first" not in chunks[1].metadata
    assert extra == {"k": 1}


async def test_the_last_part_of_a_section_is_not_repeated():
    content = "".join(str(i % 10) for i in range(2800))
    chunker = MarkdownChunker(max_chunk_size=1500, chunk_overlap=200)
    chunks = await chunker.split(Document(content=content))
    assert [len(c.content) for c in chunks] == [1500, 1500]


async def test_inline_code_in_three_backticks_does_not_open_a_fence():
    content = "# One\n```pip install x``` installs it\n# Two\n```\n# code\n```\n# Three"
    chunks = await MarkdownChunker().split(Document(content=content))
    assert [c.metadata["header"] for c in chunks] == ["One", "Two", "Three"]


async def test_fallback_split_keeps_image_links_and_comments_intact():
    image = Image(id="x", content=b"x", mime_type=MIME, filename="revenue.png")
    link = (
        "![Quarterly revenue by region, in thousands of euros, without the "
        f"discontinued units]({image.filename})"
    )
    chunker = MarkdownChunker()
    for offset in range(0, 300, 3):
        prefix = "word " * 270 + "x" * offset
        suffix = "word " * 300
        img_doc = Document(content=f"{prefix} {link} {suffix}", images=[image])
        img_chunks = await chunker.split(img_doc)
        assert any(c.images for c in img_chunks), f"image lost at offset {offset}"

        pb_doc = Document(content=f"{prefix}\n\n{create_page_break(2)}\n\n{suffix}")
        pb_chunks = await chunker.split(pb_doc)
        assert all(c.content.count("<!--") == c.content.count("-->") for c in pb_chunks), (
            f"comment split at offset {offset}"
        )


@pytest.mark.parametrize("seed", range(40))
async def test_every_word_is_in_a_chunk(seed: int):
    """Links and comments longer than a chunk don't push the text before them out."""
    rng = random.Random(seed)
    parts: list[str] = []
    for i in range(12):
        parts.append(" ".join(f"w{i}x{j}" for j in range(rng.randint(5, 120))))
        long = "x" * rng.choice([50, 300, 800, 2000, 9000])
        kinds = [f"![chart](data:image/png;base64,{long})", f"<!-- {long} -->", ""]
        parts.append(rng.choice(kinds) + rng.choice([" ", "\n", "\n\n"]))
    content = f"# Title\n{' '.join(parts)}"
    chunks = await MarkdownChunker(chunk_overlap=rng.choice([0, 50, 200])).split(
        Document(content=content)
    )
    found = {word for chunk in chunks for word in chunk.content.split()}
    assert [w for w in content.split() if w.startswith("w") and w not in found] == []


async def test_leading_page_break_before_header_creates_no_empty_chunk():
    doc = Document(content=f"{create_page_break(1)}\n\n# Title\ntext")
    chunks = await MarkdownChunker().split(doc)
    assert [c.content for c in chunks] == ["Title\n\ntext"]
    assert [c.page_number for c in chunks] == [1]


async def test_min_chunk_size_merges_short_sections():
    doc = Document(content="# A\na\n# B\n## B1\nb")
    chunks = await MarkdownChunker(min_chunk_size=1000).split(doc)
    assert len(chunks) == 1
    assert chunks[0].metadata["header"] == "A"
    assert chunks[0].metadata["start_line"] == 1
    assert chunks[0].metadata["end_line"] == 5  # noqa: PLR2004
    assert chunks[0].content == "A\n\na\n# B\n## B1\nb"


async def test_min_chunk_size_does_not_merge_past_max_chunk_size():
    doc = Document(content=f"# A\na\n# B\n{'x' * 80}")
    chunks = await MarkdownChunker(min_chunk_size=50, max_chunk_size=60, chunk_overlap=10).split(
        doc
    )
    assert len(chunks) >= 2  # noqa: PLR2004
    assert chunks[0].content == "A\n\na"
    assert chunks[0].metadata["start_line"] == 1
    assert chunks[0].metadata["end_line"] == 2  # noqa: PLR2004


if __name__ == "__main__":
    pytest.main(["-vv", __file__])
