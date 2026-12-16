"""Print-shop file of the A3 deck target: alvo/deck5/deck5_A3_grafica.pdf.

Same drawing as gerar_deck.py, in pure black and white at 600 dpi without lossy compression,
and without the 1 px lines left at the edge of the centre hole.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "alvo/deck5"))
import gerar_deck as gd  # noqa: E402

OUT = ROOT / "alvo/deck5/deck5_A3_grafica.pdf"


def without_hairlines(dark, reach=3):
    """Clear dark pixels with white on both sides within `reach` px, along x or along y."""
    out = dark.copy()
    for axis in (0, 1):
        out &= ~(~np.roll(dark, reach, axis) & ~np.roll(dark, -reach, axis))
    return out


def main():
    page, geo = gd.desenhar("A3")
    dark = without_hairlines(np.array(page) < 128)
    page = Image.fromarray(np.where(dark, 0, 255).astype(np.uint8))
    (w, h), ref = geo["tamanho_alvo_mm"], geo["referencia"]
    gd.regua(ImageDraw.Draw(page), (w - ref["casas"][0] * ref["casa_mm"]) / 2,
             (h + ref["casas"][1] * ref["casa_mm"]) / 2 + 4.5, "100 mm | deque 5 ArUcos, A3 | imprimir em 100%")
    page.point(lambda v: 255 if v > 127 else 0).convert("1").save(OUT, resolution=gd.DPI)


if __name__ == "__main__":
    main()
