from typing import Any

import httpx2

from docler.markdown import Image, create_page_break
from docler.mime_types import guess_mime_type


IMAGE_TYPES = {"jpg", "jpeg", "png", "gif", "webp", "svg"}


def process_response(
    result: list[Any], api_key: str, base_url: str
) -> tuple[list[str], list[Image]]:
    """Get the markdown and images of a job, downloading the images from its server."""
    content_parts: list[str] = []
    images: list[Image] = []
    pages = result[0]["pages"]
    job_id = result[0]["job_id"]
    headers = {"Authorization": f"Bearer {api_key}"}
    # One client for all images: their downloads reuse the connection.
    with httpx2.Client(headers=headers, timeout=60.0) as client:
        for index, page in enumerate(pages, start=1):
            page_num = page.get("page") or index
            page_markdown = page.get("md")
            for img in page.get("images", []):
                id_ = f"img-{len(images)}"
                asset_name = img["name"]
                asset_url = f"{base_url}/api/parsing/job/{job_id}/result/image/{asset_name}"
                response = client.get(asset_url)
                response.raise_for_status()
                img_type = "png"
                if "." in asset_name:
                    extension = asset_name.split(".")[-1].lower()
                    if extension in IMAGE_TYPES:
                        img_type = extension
                filename = f"{id_}.{img_type}"
                mime = guess_mime_type(filename) or f"image/{img_type}"
                image = Image(id=id_, content=response.content, mime_type=mime, filename=filename)
                images.append(image)
                if page_markdown:
                    page_markdown = page_markdown.replace(f"]({asset_name})", f"]({filename})")
            if page_markdown:
                content_parts.append(create_page_break(next_page=page_num))
                content_parts.append(page_markdown)
    return content_parts, images
