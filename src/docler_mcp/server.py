from typing import Literal

from fastmcp import FastMCP
from mcp.types import ToolAnnotations
from upath import UPath

from docler.common_types import SupportedLanguage
from docler.converters.base import DocumentConverter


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

    Writes `document.md` and extracted images to `<target_folder>/<source_stem>/`
    so converting multiple files into the same target folder does not overwrite
    earlier outputs.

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
        doc_dir = target / (source.stem or "document")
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
