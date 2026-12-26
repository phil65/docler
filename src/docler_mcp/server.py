from typing import Literal

from fastmcp import FastMCP
from mcp.types import ToolAnnotations
from upath import UPath
import yaml

from docler.common_types import SupportedLanguage
from docler.converters.base import DocumentConverter
from docler.markdown.document import FRONTMATTER_PATTERN


ConverterShorthand = Literal[
    "docling",
    "docling_remote",
    "marker",
    "mistral",
    "llamaparse",
    "datalab",
    "azure",
    "llm",
    "markitdown",
    "upstage",
]


mcp = FastMCP("docler")


def _has_same_source(folder: UPath, source: UPath) -> bool:
    markdown = folder / "document.md"
    if not markdown.is_file():
        return False
    try:
        match = FRONTMATTER_PATTERN.match(markdown.read_text(encoding="utf-8"))
        metadata = yaml.safe_load(match[1] or "") if match else None
    except ValueError, yaml.YAMLError:
        return False
    return isinstance(metadata, dict) and metadata.get("source_path") == str(source)


def _export_folder(target: UPath, source: UPath) -> UPath:
    """Reserve a new folder or reuse the previous export of this source."""
    target.mkdir(parents=True, exist_ok=True)
    stem = source.stem or "document"
    index = 1
    while True:
        folder = target / (stem if index == 1 else f"{stem}-{index}")
        try:
            folder.mkdir()
        except FileExistsError:
            if not _has_same_source(folder, source):
                index += 1
                continue
        return folder


@mcp.tool(
    annotations=ToolAnnotations(
        title="Convert to Markdown",
        read_only_hint=False,
        idempotent_hint=True,
    )
)
async def convert_to_markdown(
    # ctx: Context,
    source_path: str,
    target_folder: str,
    provider: ConverterShorthand = "mistral",
    languages: list[SupportedLanguage] | None = None,
    page_range: str | None = None,
) -> str:
    """Convert a document to markdown and images.

    Writes `document.md` and extracted images to `<target_folder>/<source_stem>/`.
    Files with the same stem get separate folders such as `report`, `report-2`,
    and `report-3`. Converting the same source again updates its folder.

    Args:
        source_path: Path to the source document (PDF, powerpoint, images, ...)
        target_folder: Base directory under which a subfolder named after the source
            file stem is created for the resulting markdown and images
        provider: The provider to use for conversion.
        languages: Used languages in the document, if known.
        page_range: 1-based page range, for example "1,4-7,9-10"
    """
    converters: list[type[DocumentConverter]] = DocumentConverter.get_available_providers()
    converter_cls = next((i for i in converters if provider == i.NAME), None)
    if converter_cls is None:
        available = ", ".join(sorted(i.NAME for i in converters)) or "none"
        return f"Error: provider {provider!r} is not available here (available: {available})."
    try:
        target = UPath(target_folder).expanduser()
        source = UPath(source_path).expanduser()
        converter = converter_cls(languages=languages, page_range=page_range)
        # await ctx.info(f"Starting conversion for {source_path} using {provider!r}...")
        document = await converter.convert_file(source)
        doc_dir = _export_folder(target, source)
        # await ctx.info(f"Exporting to {doc_dir}...")
        await document.export_to_directory(doc_dir)
        files_str = "\n".join(f"- {i}" for i in sorted(doc_dir.iterdir()))
    except FileNotFoundError as e:
        return f"Error: {e}. Is the path correct? Current cwd is {UPath.cwd()}."
    else:
        return f"Conversion successful. Files created in {doc_dir}:\n{files_str}"


if __name__ == "__main__":
    import logging

    logging.basicConfig()
    mcp.run()
