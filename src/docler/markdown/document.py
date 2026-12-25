"""Data models for document representation."""

import contextlib
from datetime import datetime
import mimetypes
import os.path
import re
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote, unquote

from pydantic import Field
from schemez import MimeType, Schema
import upath

from docler.log import get_logger
from docler.markdown.image import Image
from docler.markdown.utils import create_image_reference


if TYPE_CHECKING:
    from upath.types import JoinablePathLike


logger = get_logger(__name__)

ImageReferenceFormat = Literal["inline_base64", "file_paths", "keep_internal"]

# The delimiters are lines of their own: a value can contain "---".
FRONTMATTER_PATTERN = re.compile(r"---[ \t\r]*\n(.*?\n)?---[ \t\r]*(?:\n|\Z)", re.DOTALL)
_TITLE_SUFFIX_RE = re.compile(r"""^(.+?)\s+(?:"[^"]*"|'[^']*')$""")
_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def _parse_image_target(raw_target: str) -> str:
    """Extract the destination path or URL from a markdown image link target."""
    target = raw_target.strip()
    if match := _TITLE_SUFFIX_RE.match(target):
        target = match.group(1).strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1]
    return target


def _coerce_frontmatter_str(value: Any) -> str | None:
    """Coerce common YAML frontmatter values (numbers, lists) to a string."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = [str(item) for item in value if item is not None]
        return ", ".join(parts) if parts else None
    return str(value)

MEDIA_SUFFIX = re.compile(
    r"\.(apng|avif|bmp|emf|gif|heic|heif|ico|jfif|jp2|jpe|jpeg|jpg|jpm|jpx|jxl|mj2|pbm|pgm|png|pnm"
    r"|ppm|svg|tif|tiff|webp|wmf"
    r"|aac|flac|m4a|mp3|oga|ogg|opus|wav|weba|wma"
    r"|avi|m4v|mkv|mov|mp4|mpeg|mpg|ogv|webm|wmv"
    r"|pdf)",
    re.IGNORECASE,
)
"""Files that a document can load and save. A list of our own: what `mimetypes` takes for media
depends on the system, and includes source code (`.ts`)."""


def _leaves_url(name: str) -> bool:
    """Whether a name leads out of a remote folder in a way that only the server's side sees.

    HTTP clients decode `%2e%2e` to `..`. What follows `?` or `#` is no part of the path, so the
    file has another type than the name says (`admin?x.png`).
    """
    decoded = unquote(name)
    while decoded != name:
        name, decoded = decoded, unquote(decoded)
    return ".." in re.split(r"[/\\]", name) or "?" in name or "#" in name


def _media_path(folder: upath.UPath, name: str) -> upath.UPath | None:
    """Get the path of an image, audio, video or PDF file that a document names.

    The document may come from anyone: None if the name has another type (`.bashrc`), leads
    out of the folder (`../x.png`, an absolute path, a symlink) or names another storage.
    """
    if "\0" in name:  # Windows only refuses it when the file is opened
        return None
    try:
        if folder.protocol not in {"", "file", "local"}:
            if _leaves_url(name):
                return None
            path = folder / name
            # UPath's own resolve() only normalizes; the one for HTTP sends requests.
            inside = upath.UPath.resolve(folder) in upath.UPath.resolve(path).parents
        else:
            folder = upath.UPath(folder.path)
            path = folder / name
            # Compared as text first: resolving a network share would contact its server.
            root = upath.UPath(os.path.normpath(str(folder.absolute())))
            target = upath.UPath(os.path.normpath(str(path.absolute())))
            inside = root in target.parents and root.resolve() in path.resolve().parents
    except ValueError, OSError:  # another protocol, a symlink loop
        return None
    return path if inside and MEDIA_SUFFIX.fullmatch(path.suffix) else None


class Document(Schema):
    """Represents a processed document with its content and metadata."""

    content: str
    """Markdown formatted content with internal image references."""

    images: list[Image] = Field(default_factory=list)
    """List of images referenced in the content."""

    title: str | None = None
    """Document title if available."""

    author: str | None = None
    """Document author if available."""

    created: datetime | None = None
    """Document creation timestamp if available."""

    modified: datetime | None = None
    """Document last modification timestamp if available."""

    source_path: str | None = None
    """Original source path of the document if available."""

    mime_type: MimeType | None = None
    """MIME type of the source document if available."""

    metadata: dict[str, Any] = Field(default_factory=dict)
    """Metadata of the document."""

    @property
    def page_count(self) -> int:
        return self.content.count("<!-- docler:page_break ")

    @classmethod
    async def from_file(cls, file_path: JoinablePathLike, *, load_images: bool = True) -> Document:
        """Load a Document from a markdown file, parsing embedded images and metadata.

        Only image, audio, video and PDF files in the file's folder are loaded; the links to
        others stay as they are.

        Args:
            file_path: Path to the markdown file.
            load_images: Whether to parse and load images (inline base64 or file paths).

        Returns:
            Document instance reconstructed from the markdown file.
        """
        import yaml
        from yaml.constructor import ConstructorError

        path = upath.UPath(file_path)
        text = path.read_text(encoding="utf-8")

        # Parse frontmatter if present
        frontmatter = {}
        content = text
        if match := FRONTMATTER_PATTERN.match(text):
            try:
                block = yaml.safe_load(match[1] or "")
            except ConstructorError, ValueError:  # e.g. a tuple or an invalid date
                block = {}
            except yaml.YAMLError:
                block = None
            if isinstance(block, dict):  # else it's text between two thematic breaks
                frontmatter = block
                content = text[match.end() :].lstrip("\n")

        # Find all image references: ![id](url)
        image_pattern = re.compile(r"!\[([^\]]+)\]\(([^)]+)\)")
        images: list[Image] = []
        image_ids_seen: set[str] = set()

        def _parse_image_ref(match: re.Match[str]) -> None:
            img_id = match.group(1)
            img_target = _parse_image_target(match.group(2))
            if img_id in image_ids_seen or not img_target:
                return
            if img_target.startswith("data:"):
                # Inline base64 image
                mime_type = img_target.split(";")[0][5:]
                b64_data = img_target.split(",", 1)[1]
                image = Image(id=img_id, content=b64_data, mime_type=mime_type)
                images.append(image)
                image_ids_seen.add(img_id)
            elif _URL_SCHEME_RE.match(img_target):
                # Remote URL: leave the link as-is
                return
            elif load_images:
                # Local file path reference; decode URL-encoded characters (e.g. %20)
                rel_path = unquote(img_target)
                img_path = _media_path(path.parent, rel_path)
                if img_path is None:
                    msg = "Not loading %r: only media files in the document's folder are"
                    logger.warning(msg, img_target)
                elif img_path.is_file():
                    mime_type = None
                    with contextlib.suppress(Exception):
                        mime_type, _ = mimetypes.guess_type(str(img_path))
                    content_bytes = img_path.read_bytes()
                    image = Image(
                        id=img_id,
                        content=content_bytes,
                        mime_type=mime_type or "application/octet-stream",
                        filename=rel_path,
                        metadata={"source_path": str(img_path)},
                    )
                    images.append(image)
                    image_ids_seen.add(img_id)

        for match in image_pattern.finditer(content):
            _parse_image_ref(match)

        raw_meta = frontmatter.get("metadata")
        metadata = raw_meta if isinstance(raw_meta, dict) else {}

        # Remove frontmatter from content if present
        doc = cls(
            content=content,
            images=images,
            title=_coerce_frontmatter_str(frontmatter.get("title")),
            author=_coerce_frontmatter_str(frontmatter.get("author")),
            created=None,
            modified=None,
            source_path=str(path),
            mime_type=frontmatter.get("mime_type"),
            metadata=metadata,
        )
        if created_val := frontmatter.get("created"):
            with contextlib.suppress(Exception):
                doc.created = datetime.fromisoformat(str(created_val))
        if modified_val := frontmatter.get("modified"):
            with contextlib.suppress(Exception):
                doc.modified = datetime.fromisoformat(str(modified_val))
        return doc

    @classmethod
    async def from_directory(
        cls,
        dir_path: JoinablePathLike,
        *,
        md_filename: str | None = None,
        load_images: bool = True,
    ) -> Document:
        """Load a Document from a directory containing markdown and image files.

        Args:
            dir_path: Directory containing the markdown and image files.
            md_filename: Name of the markdown file
                         (defaults to document.md or first .md file).
            load_images: Whether to load images referenced in the markdown.

        Returns:
            Document instance reconstructed from the directory.
        """
        dirp = upath.UPath(dir_path)
        if not dirp.exists() or not dirp.is_dir():
            msg = f"Directory not found: {dir_path}"
            raise FileNotFoundError(msg)

        # Find markdown file
        md_path = None
        if md_filename:
            candidate = dirp / md_filename
            if candidate.exists():
                md_path = candidate
        if md_path is None:
            # Fallback: look for document.md or any .md file
            for name in ("document.md", "index.md"):
                candidate = dirp / name
                if candidate.exists():
                    md_path = candidate
                    break
            if md_path is None:
                md_files = list(dirp.glob("*.md"))
                if md_files:
                    md_path = md_files[0]
        if md_path is None:
            msg = f"No markdown file found in {dir_path}"
            raise FileNotFoundError(msg)

        # Use from_file to parse markdown and images
        doc = await cls.from_file(md_path, load_images=load_images)
        doc.source_path = str(dirp)
        return doc

    def _build_markdown(
        self,
        *,
        include_frontmatter: bool = False,
        image_format: ImageReferenceFormat = "file_paths",
    ) -> str:
        """Create a markdown document with optional frontmatter and image handling.

        Args:
            include_frontmatter: Whether to include YAML frontmatter with doc metadata
            image_format: How to handle images in the output

        Returns:
            Complete markdown document as string
        """
        import yaml

        # Create frontmatter if requested
        frontmatter_content = ""
        if include_frontmatter:
            # Collect frontmatter data
            fm_data: dict[str, Any] = {}
            if self.title:
                fm_data["title"] = self.title
            if self.author:
                fm_data["author"] = self.author
            if self.created:
                fm_data["created"] = self.created.isoformat()
            if self.modified:
                fm_data["modified"] = self.modified.isoformat()
            if self.source_path:
                fm_data["source_path"] = self.source_path
            if self.mime_type:
                fm_data["mime_type"] = self.mime_type
            if self.page_count:
                fm_data["page_count"] = self.page_count

            # Include document metadata
            if self.metadata:
                fm_data["metadata"] = self.metadata

            # Generate YAML frontmatter
            if fm_data:
                yaml_text = yaml.dump(fm_data, default_flow_style=False, sort_keys=False)
                frontmatter_content = f"---\n{yaml_text}---\n\n"

        # Handle different image formats
        processed_content = self.content

        if image_format == "inline_base64":
            # Replace image references with base64 data URLs
            for image in self.images:
                if image.filename and image.content:
                    raw_path = re.escape(image.filename)
                    encoded_path = re.escape(quote(image.filename, safe="/"))
                    dest_pattern = (
                        f"(?:{raw_path}|{encoded_path})" if encoded_path != raw_path else raw_path
                    )
                    pattern = (
                        rf"!\[{re.escape(image.id)}\]\(\s*"
                        rf"(?:<{dest_pattern}>|{dest_pattern})"
                        r"""(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)"""
                    )
                    data_url = image.to_base64_url()
                    replacement = create_image_reference(image.id, data_url)
                    processed_content = re.sub(
                        pattern,
                        lambda _, rep=replacement: rep,
                        processed_content,
                    )

        # Combine frontmatter and processed content
        return frontmatter_content + processed_content

    def _save_images(self, folder: upath.UPath) -> None:
        """Save the images with a filename to a folder."""
        for image in self.images:
            if not image.filename or not image.content:  # no content: its file wasn't found
                continue
            if path := _media_path(folder, image.filename):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(image.content)
            else:
                msg = "Not saving image %r: %r is no name for a media file in the folder"
                logger.warning(msg, image.id, image.filename)

    async def export_to_directory(
        self,
        output_dir: JoinablePathLike,
        *,
        include_frontmatter: bool = True,
        md_filename: str | None = None,
    ):
        """Export the document content and images to a directory.

        Saves the markdown content to 'document.md' and images to separate files
        within the specified directory. Assumes markdown content uses relative paths.
        Images whose filename isn't one of a media file in the directory are left out.

        Args:
            output_dir: The directory path to export to.
            include_frontmatter: Whether to include YAML frontmatter
            md_filename: Filename of the markdown file (defaults to document.md)
        """
        dir_path = upath.UPath(output_dir)
        dir_path.mkdir(parents=True, exist_ok=True)

        # Build markdown with requested options
        markdown_content = self._build_markdown(
            include_frontmatter=include_frontmatter,
            image_format="file_paths",
        )

        # Save markdown content
        md_path = dir_path / (md_filename or "document.md")
        md_path.write_text(markdown_content, encoding="utf-8")

        self._save_images(dir_path)

    async def export_to_markdown_file(
        self,
        output_path: JoinablePathLike,
        *,
        include_frontmatter: bool = True,
        inline_images: bool = True,
    ):
        """Export the document as a markdown file with configurable options.

        Args:
            output_path: The file path to save the markdown file to.
            include_frontmatter: Whether to include YAML frontmatter
            inline_images: Whether to embed images as base64 data URLs (True)
                          or keep as file paths (False)
        """
        # Build markdown with requested options
        markdown_content = self._build_markdown(
            include_frontmatter=include_frontmatter,
            image_format="inline_base64" if inline_images else "file_paths",
        )

        # Save to file
        md_path = upath.UPath(output_path)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(markdown_content, encoding="utf-8")

        # If not using inline images, save the image files
        if not inline_images:
            self._save_images(md_path.parent)

    def to_markdown(
        self,
        *,
        include_frontmatter: bool = False,
        inline_images: bool = False,
    ) -> str:
        """Convert document to markdown with optional frontmatter and inline images.

        Args:
            include_frontmatter: Whether to include YAML frontmatter
            inline_images: Whether to embed images as base64 data URLs

        Returns:
            Complete markdown document as string
        """
        return self._build_markdown(
            include_frontmatter=include_frontmatter,
            image_format="inline_base64" if inline_images else "file_paths",
        )
