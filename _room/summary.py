"""Prints the page /summary/ to the one-page PDF.
Needs Playwright, fontTools and the built site served on port 4000: python3 _room/summary.py"""

import base64, io
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from playwright.sync_api import sync_playwright


def still(family, file, weight, **place):
    """One style of a variable font. Chrome would store the variable one as loose outlines, which print and copy badly."""
    font = instancer.instantiateVariableFont(TTFont(f"assets/fonts/{file}.woff2"), place)
    data = io.BytesIO()
    font.save(data)
    source = base64.b64encode(data.getvalue()).decode()
    return f'@font-face{{font-family:"{family}";font-weight:{weight};src:url(data:font/woff2;base64,{source})}}'


FONTS = [
    still("Still Display", "room-serif-display-latin", 500, opsz=36),
    still("Still Serif", "room-serif-latin", 400, wght=400),
    still("Still Serif", "room-serif-latin", 600, wght=600),
    ':root{--display:"Still Display";--serif:"Still Serif"}',
]
# A PDF can hold a JPEG as it is. Any other picture is stored without loss and takes ten times the space.
JPEG = """Promise.all([...document.images].map((im) => {
    const c = document.createElement("canvas");
    c.width = im.naturalWidth;
    c.height = im.naturalHeight;
    c.getContext("2d").drawImage(im, 0, 0);
    im.src = c.toDataURL("image/jpeg", 0.9);
    return im.decode();
}))"""

with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page()
    page.goto("http://localhost:4000/summary/", wait_until="networkidle")
    page.add_style_tag(content="".join(FONTS))
    page.evaluate(JPEG)
    page.evaluate("document.fonts.ready")
    page.pdf(path="assets/pdf/NguyenHongPhuc_one_page.pdf", prefer_css_page_size=True, print_background=True, tagged=True)
    b.close()
