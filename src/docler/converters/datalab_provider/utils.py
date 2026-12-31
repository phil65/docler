"""Document converter using DataLab's API."""

import asyncio
import base64
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
import re
from typing import Any

import anyenv

from docler.log import get_logger
from docler.markdown import Image, create_image_reference, create_page_break
from docler.mime_types import guess_mime_type
from docler.utils import pil_to_bytes


logger = get_logger(__name__)

API_BASE = "https://www.datalab.to/api/v1"
MAX_POLLS = 300
POLL_INTERVAL = 2
MAX_POLL_ERRORS = 5
RETRYABLE_STATUS_CODES = frozenset({408, 429})


def _normalize_markdown_images(content: str, image_replacements: dict[str, tuple[str, str]]) -> str:
    """Normalize image references in markdown content.

    Args:
        content: Original markdown content with image references
        image_replacements: Map of original file names to (image_id, filename) tuples

    Returns:
        Markdown with normalized image references
    """
    # First replace file paths in markdown links
    result = content
    for original_name, (_, filename) in image_replacements.items():
        result = result.replace(f"]({original_name})", f"]({filename})")

    # Then fix image alt texts with proper IDs
    def replace_image_alt(match: re.Match[str]) -> str:
        """Replace image alt text with appropriate image ID."""
        filename = match.group(2)
        # Get the correct image ID for this filename
        for orig_name, (img_id, new_filename) in image_replacements.items():
            if filename in (new_filename, orig_name):
                return create_image_reference(img_id, filename)
        # If no match found, keep the alt text
        return create_image_reference(match.group(1), filename)

    # Replace in all image patterns
    result = re.sub(r"!\[(.*?)\]\((.*?)\)", replace_image_alt, result)

    # Replace any remaining empty image refs with proper IDs
    for img_id, filename in image_replacements.values():
        result = result.replace(f"![]({filename})", f"![{img_id}]({filename})")

    return result


def _with_detail(err: anyenv.ResponseError) -> anyenv.ResponseError:
    """Attach Datalab's `detail` / `error` response message to a ResponseError."""
    if err.response is None:
        return err
    detail: str | None = None
    try:
        body = err.response.json()
    except anyenv.JsonLoadError:
        body = None
    if isinstance(body, dict):
        raw = body.get("detail") or body.get("error")
        if raw:
            detail = str(raw)
    if not detail and err.response.text:
        detail = err.response.text.strip()[:500]
    if not detail:
        return err
    return anyenv.ResponseError(f"{err}: {detail}", err.response)


def _retry_after_seconds(err: anyenv.ResponseError) -> float | None:
    """Parse a `Retry-After` response header into seconds, if present and valid."""
    if err.response is None:
        return None
    raw = err.response.headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw.strip()))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw.strip())
    except TypeError, ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def _retry_delay(err: anyenv.HttpError, consecutive_errors: int) -> float:
    """Compute wait time before the next poll after a transient error."""
    if isinstance(err, anyenv.ResponseError):
        retry_after = _retry_after_seconds(err)
        if retry_after is not None:
            return retry_after
    backoff = float(POLL_INTERVAL) * (2 ** (consecutive_errors - 1))
    return min(backoff, max(float(POLL_INTERVAL) * 16, 30.0))


async def get_response(
    form: dict[str, Any],
    files: dict[str, Any],
    api_key: str,
) -> dict[str, Any]:
    headers = {"X-Api-Key": api_key}
    url = f"{API_BASE}/convert"
    # One connection for the submission and all polls.
    async with anyenv.http_session() as session:
        try:
            response = await session.post(url, data=form, files=files, headers=headers)
        except anyenv.ResponseError as err:
            raise _with_detail(err) from err
        json_data = response.json()
        if not json_data["success"]:
            msg = f"Failed to submit conversion: {json_data['error']}"
            raise ValueError(msg)
        check_url = json_data["request_check_url"]
        consecutive_errors = 0
        wait: float = POLL_INTERVAL
        for _ in range(MAX_POLLS):
            await asyncio.sleep(wait)
            try:
                result = await session.get_json(check_url, headers=headers, return_type=dict)
            except anyenv.ResponseError as err:
                retryable = (
                    err.status_code in RETRYABLE_STATUS_CODES or 500 <= err.status_code < 600  # noqa: PLR2004
                )
                consecutive_errors += 1
                if not retryable or consecutive_errors >= MAX_POLL_ERRORS:
                    raise _with_detail(err) from err
                wait = _retry_delay(err, consecutive_errors)
                logger.warning(
                    "DataLab poll failed with HTTP %d (%d/%d); retrying in %.2fs",
                    err.status_code,
                    consecutive_errors,
                    MAX_POLL_ERRORS,
                    wait,
                )
                continue
            except anyenv.RequestError as err:
                consecutive_errors += 1
                if consecutive_errors >= MAX_POLL_ERRORS:
                    raise
                wait = _retry_delay(err, consecutive_errors)
                logger.warning(
                    "DataLab poll connection error (%d/%d): %s; retrying in %.2fs",
                    consecutive_errors,
                    MAX_POLL_ERRORS,
                    err,
                    wait,
                )
                continue
            consecutive_errors = 0
            wait = POLL_INTERVAL
            if result["status"] == "complete":
                break
        else:
            msg = "Conversion timed out"
            raise TimeoutError(msg)

    if not result["success"]:
        msg = f"Conversion failed: {result['error']}"
        raise ValueError(msg)
    return result


def process_response(result: dict[str, Any]) -> tuple[str, list[Image]]:
    images: list[Image] = []
    md_content = result["markdown"]

    # Convert DataLab page break format to standard format
    # DataLab uses a format like "{2}--------------" when paginate=True
    # Make pattern flexible to handle variations in spacing and dash count
    page_break_pattern = r"(?:^|\n\n)\s*\{(\d+)\}\s*-+\s*?(?=\n\n)"

    def replace_page_break(match: re.Match[str]) -> str:
        try:
            page_num = int(match.group(1))
            # Leave the trailing blank line for the next marker on an empty page.
            return "\n\n" + create_page_break(next_page=page_num + 1)
        except (ValueError, IndexError) as e:
            logger.warning("Failed to parse page number from page break marker: %s", e)
            # Return the original match if we can't parse it
            return match.group(0)

    # Count matches before replacement for logging
    original_count = len(re.findall(page_break_pattern, md_content))
    md_content = re.sub(page_break_pattern, replace_page_break, md_content)
    if original_count > 0:
        msg = "Converted %d DataLab page breaks to standard format"
        logger.debug(msg, original_count)
    if result.get("images"):
        image_replacements = {}
        for i, (original_name, img_data) in enumerate(result["images"].items()):
            img_id = f"img-{i}"
            ext = original_name.split(".")[-1].lower()
            if not isinstance(img_data, str):
                # Local marker returns PIL images, the DataLab API base64 strings.
                from PIL import Image as PILImage

                image_format = PILImage.registered_extensions().get(f".{ext}")
                if image_format is None or (
                    image_format == "JPEG" and img_data.mode in {"RGBA", "LA", "P"}
                ):
                    image_format, ext = "PNG", "png"
                content = pil_to_bytes(img_data, image_format=image_format)
            else:
                if img_data.startswith("data:"):
                    img_data = img_data.split(",", 1)[1]
                content = base64.b64decode(img_data)
            fname = f"{img_id}.{ext}"
            image_replacements[original_name] = (img_id, fname)
            mime = guess_mime_type(fname) or f"image/{ext}"
            image = Image(id=img_id, content=content, mime_type=mime, filename=fname)
            images.append(image)

        md_content = _normalize_markdown_images(md_content, image_replacements)
    return md_content, images
