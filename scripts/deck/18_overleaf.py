"""Bundle a paper for Overleaf: writes paper/overleaf_<name>.zip. Name: deck5 (default) or landing.

Run 16_numbers.py, 17_figures.py and 24_landing_figures.py first. In Overleaf: New Project > Upload Project, compile with pdfLaTeX.
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
FIGURES = {"deck5": ("setup", "one_marker", "moments", "speed", "visible"), "landing": ("setup", "moments", "reach", "requirements", "link")}

if __name__ == "__main__":
    paper = (sys.argv[1:] or ["deck5"])[0]
    out = PAPER / f"overleaf_{paper}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as bundle:
        for source, name in ((f"{paper}.tex", "main.tex"), ("refs_deck.bib", "refs_deck.bib"), ("numbers_deck.tex", "numbers_deck.tex")):
            bundle.write(PAPER / source, name)
        for name in FIGURES[paper]:
            bundle.write(ROOT / f"figures/deck5/{name}.pdf", f"figures/deck5/{name}.pdf")
    print(out.relative_to(ROOT))
