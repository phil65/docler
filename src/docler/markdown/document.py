"""Data models for document representation."""

import base64
import contextlib
from datetime import datetime
import mimetypes
import os.path
import re
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import unquote, unquote_to_bytes

from pydantic import Field, ValidationError
from schemez import MimeType, Schema
import upath

from docler.log import get_logger
from docler.markdown.image import Image
from docler.markdown.utils import IMAGE_LINK_PATTERN, create_image_reference, image_link_names


if TYPE_CHECKING:
    from upath.types import JoinablePathLike


logger = get_logger(__name__)

ImageReferenceFormat = Literal["inline_base64", "file_paths", "keep_internal"]

# The delimiters are lines of their own: a value can contain "---".
FRONTMATTER_PATTERN = re.compile(r"---[ \t\r]*\n(.*?\n)?---[ \t\r]*(?:\n|\Z)", re.DOTALL)
_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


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


def _unique_image_id(alt: str, seen_ids: set[str]) -> str:
    """Pick a unique image ID from alt text, falling back to `img-N` when empty."""
    base = alt.strip()
    if not base:
        idx = 0
        while f"img-{idx}" in seen_ids:
            idx += 1
        return f"img-{idx}"
    if base not in seen_ids:
        return base
    idx = 2
    while f"{base}-{idx}" in seen_ids:
        idx += 1
    return f"{base}-{idx}"


def _parse_data_url(url: str) -> tuple[str, bytes] | None:
    """Parse a `data:` URL into `(mime_type, raw_bytes)`, or None if malformed."""
    header, sep, payload = url[5:].partition(",")
    if not sep:
        return None
    parts = [part.strip() for part in header.split(";")]
    mime_type = parts[0] or "text/plain"
    is_base64 = any(part.lower() == "base64" for part in parts[1:])
    if is_base64:
        data = "".join(unquote(payload).split())
        data += "=" * (-len(data) % 4)  # the padding is optional, as in browsers
        try:
            return mime_type, base64.b64decode(data, validate=True)
        except ValueError:
            return None
    return mime_type, unquote_to_bytes(payload)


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

        # Find all image references: ![alt](url)
        images: list[Image] = []
        image_ids_seen: set[str] = set()
        targets_seen: set[str] = set()

        def _parse_data_image(alt: str, img_target: str) -> None:
            key = f"data:{img_target}"
            if key in targets_seen:
                return
            parsed = _parse_data_url(img_target)
            if parsed is None:
                return
            mime_type, content_bytes = parsed
            img_id = _unique_image_id(alt, image_ids_seen)
            try:
                image = Image(id=img_id, content=content_bytes, mime_type=mime_type)
            except ValidationError:
                return
            images.append(image)
            image_ids_seen.add(img_id)
            targets_seen.add(key)

        def _parse_local_image(alt: str, img_target: str, names: tuple[str, ...]) -> None:
            # Local file path reference. Each spelling has to stay within the folder.
            paths = [(name, _media_path(path.parent, name)) for name in names]
            for name, img_path in paths:
                if img_path is None or not img_path.is_file():
                    continue
                resolved = (
                    upath.UPath.resolve(img_path)
                    if img_path.protocol not in {"", "file", "local"}
                    else img_path.resolve()
                )
                key = f"file:{resolved}"
                if key in targets_seen:
                    return
                mime_type = None
                with contextlib.suppress(Exception):
                    mime_type, _ = mimetypes.guess_type(str(img_path))
                content_bytes = img_path.read_bytes()
                img_id = _unique_image_id(alt, image_ids_seen)
                image = Image(
                    id=img_id,
                    content=content_bytes,
                    mime_type=mime_type or "application/octet-stream",
                    filename=name,
                    metadata={"source_path": str(img_path)},
                )
                images.append(image)
                image_ids_seen.add(img_id)
                targets_seen.add(key)
                return
            if any(img_path is None for _, img_path in paths):
                msg = "Not loading %r: only media files in the document's folder are"
                logger.warning(msg, img_target)

        for match in IMAGE_LINK_PATTERN.finditer(content):
            alt = match.group(1)
            names = image_link_names(match.group(2))
            img_target = names[0]
            if not img_target:
                continue
            if img_target.startswith("data:"):
                _parse_data_image(alt, img_target)
            elif _URL_SCHEME_RE.match(img_target):
                continue
            elif load_images:
                _parse_local_image(alt, img_target, names)

        metadata = frontmatter.get("metadata")
        if not isinstance(metadata, dict):
            if metadata is not None:
                msg = "Ignoring the front matter metadata of %s: it is a %s, not a mapping"
                logger.warning(msg, path, type(metadata).__name__)
            metadata = {}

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
            by_filename: dict[str, list[Image]] = {}
            for image in self.images:
                if image.filename and image.content:
                    by_filename.setdefault(image.filename, []).append(image)

            if by_filename:

                def _inline(match: re.Match[str]) -> str:
                    alt = match.group(1)
                    for name in image_link_names(match.group(2)):
                        if candidates := by_filename.get(name):
                            image = next(
                                (img for img in candidates if img.id == alt),
                                candidates[0],
                            )
                            return create_image_reference(alt, image.to_base64_url())
                    return match.group(0)

                processed_content = IMAGE_LINK_PATTERN.sub(_inline, processed_content)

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
