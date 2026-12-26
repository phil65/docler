"""Front matter of markdown files written and read by Document."""

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest

from docler.markdown import Document


if TYPE_CHECKING:
    from pathlib import Path


async def _load(path: Path, text: str) -> Document:
    path.write_text(text, encoding="utf-8")
    return await Document.from_file(path)


@pytest.mark.parametrize(
    ("title", "metadata"),
    [
        ("Report", {"a": 1}),
        ("Report --- final", {"a": 1}),
        ("---", {"a": "---"}),
        # What LLMProofReader adds with include_diffs=True
        ("T", {"diff": "--- original\n\n+++ corrected\n\n@@ -1 +1 @@\n\n-Tha\n\n+The\n---\n"}),
    ],
)
async def test_front_matter_survives_a_round_trip(
    title: str, metadata: dict[str, Any], tmp_path: Path
):
    created = datetime(2024, 5, 1, tzinfo=UTC)
    doc = Document(content="body\n\n---\n\nmore", title=title, metadata=metadata, created=created)
    loaded = await _load(tmp_path / "doc.md", doc.to_markdown(include_frontmatter=True))
    assert loaded.title == title
    assert loaded.metadata == metadata
    assert loaded.created == created
    assert loaded.content == doc.content


@pytest.mark.parametrize(
    "text",
    [
        "---\n\nIntro text\n\n---\n\nSecond section\n",
        "---\n\n# Intro\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n",
        "---\n\n- a: b: c\n\n---\n\ntext\n",
        "---\n---\n\nbody\n",
        "--- a line of text ---\n",
        "---",
    ],
    ids=["breaks", "break-and-table", "not-yaml", "empty", "inline", "only-a-break"],
)
async def test_text_after_a_thematic_break_is_content(text: str, tmp_path: Path):
    doc = await _load(tmp_path / "doc.md", text)
    assert doc.content == text
    assert doc.title is None
    assert doc.metadata == {}


async def test_front_matter_of_other_tools(tmp_path: Path):
    doc = await _load(tmp_path / "doc.md", "--- \ntitle: T\n---")
    assert (doc.title, doc.content) == ("T", "")


async def test_metadata_yaml_cannot_load_is_left_out(tmp_path: Path):
    markdown = Document(content="body", metadata={"size": (1, 2)}).to_markdown(
        include_frontmatter=True
    )
    assert (await _load(tmp_path / "doc.md", markdown)).content == "body"
    markdown = "---\ndate: 2024-13-45\n---\nbody"
    assert (await _load(tmp_path / "doc.md", markdown)).content == "body"


async def test_front_matter_coerces_common_yaml_types(tmp_path: Path):
    doc = await _load(
        tmp_path / "doc.md",
        "---\ntitle: 2024\nauthor: [Ann, Bob]\nmetadata:\n---\nbody",
    )
    assert doc.title == "2024"
    assert doc.author == "Ann, Bob"
    assert doc.metadata == {}
    assert doc.content == "body"


async def test_metadata_that_is_no_mapping_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    doc = await _load(tmp_path / "doc.md", "---\nmetadata: [draft, internal]\n---\nbody")
    assert doc.metadata == {}
    assert "Ignoring the front matter metadata" in caplog.text
    caplog.clear()
    await _load(tmp_path / "doc.md", "---\nmetadata:\n---\nbody")
    assert not caplog.text
