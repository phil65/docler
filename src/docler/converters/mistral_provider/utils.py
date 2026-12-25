import base64
from typing import TYPE_CHECKING

from docler.markdown import Image


if TYPE_CHECKING:
    from mistralai.client.models import OCRImageObject, OCRResponse


def get_images(response: OCRResponse) -> list[Image]:
    """Get the images of all pages, under the ids the markdown refers to them by."""
    return [
        convert_image(img)
        for page in response.pages
        for img in page.images
        if img.id and img.image_base64
    ]


def convert_image(img: OCRImageObject) -> Image:
    img_data = img.image_base64
    assert img_data
    if img_data.startswith("data:image/"):
        header, img_data = img_data.split(",", 1)
        mime = header.split(":")[1].split(";")[0]
        ext = mime.split("/")[-1]
    else:
        mime = "image/jpeg"
        ext = "jpeg"
    img_bytes = base64.b64decode(img_data)
    filename = img.id if img.id.endswith(f".{ext}") else f"{img.id}.{ext}"
    return Image(id=img.id, content=img_bytes, mime_type=mime, filename=filename)
