"""Figures in the markdown of Azure Document Intelligence.

The format: https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/concept/markdown-elements
"""

from docler.converters.azure_provider.utils import update_content
from docler.markdown import Image


def _image(index: int) -> Image:
    return Image(
        id=f"img-{index}", content=b"x", mime_type="image/png", filename=f"img-{index}.png"
    )


def test_captions_are_kept():
    content = """Intro

<figure>
<figcaption>Figure 1: Revenue by region</figcaption>

EMEA 40 %

</figure>

<figure>

12

</figure>

Outro"""
    images = [_image(0), _image(1)]
    first = "![img-0](img-0.png)\n\nFigure 1: Revenue by region"
    assert update_content(content, images) == f"Intro\n\n{first}\n\n![img-1](img-1.png)\n\nOutro"
    assert [i.description for i in images] == ["Figure 1: Revenue by region", None]
