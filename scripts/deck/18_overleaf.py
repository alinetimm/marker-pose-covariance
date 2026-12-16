"""Bundle paper/deck5.tex for Overleaf: writes paper/overleaf_deck5.zip.

Run 16_numbers.py and 17_figures.py first. In Overleaf: New Project > Upload Project, compile with pdfLaTeX.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER, FIGURES = ROOT / "paper", ("setup", "one_marker", "ablation", "speed", "visible")

if __name__ == "__main__":
    out = PAPER / "overleaf_deck5.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as bundle:
        for source, name in (("deck5.tex", "main.tex"), ("refs_deck.bib", "refs_deck.bib"), ("numbers_deck.tex", "numbers_deck.tex")):
            bundle.write(PAPER / source, name)
        for name in FIGURES:
            bundle.write(ROOT / f"figures/deck5/{name}.pdf", f"figures/deck5/{name}.pdf")
    print(out.relative_to(ROOT))
