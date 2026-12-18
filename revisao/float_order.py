"""Check that no figure or table of a two-column PDF starts before its first mention in the text.

Run: python revisao/float_order.py paper.pdf
Reading order is (page, column, y). A float that spans both columns is read before both columns of its page.
Captions are found as "Fig. N." or "TABLE N" at the start of a line. Mentions are "Fig. N", "Table N" or
"Tables N" elsewhere. A figure is placed by its caption, which sits under its graphic: with floats at the top
of a column or page, that is enough to compare it with the text around it.
"""
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "X": 10}


def lines(pdf):
    """Every line of the PDF as (page, page width, x0, x1, y0, list of words)."""
    xml = subprocess.run(["pdftotext", "-bbox-layout", pdf, "-"], capture_output=True, text=True).stdout
    xml = re.sub(r"<!DOCTYPE[^>]*>", "", xml).replace('xmlns="http://www.w3.org/1999/xhtml"', "")
    root = ET.fromstring(xml)
    for number, page in enumerate(root.iter("page"), 1):
        width = float(page.get("width"))
        for line in page.iter("line"):
            words = [w.text or "" for w in line.iter("word")]
            boxes = [w for w in line.iter("word")]
            if words:
                yield (number, width, float(boxes[0].get("xMin")), float(boxes[-1].get("xMax")),
                       float(boxes[0].get("yMin")), words)


def label(kind, token):
    """Number of a figure or table from the token after "Fig." or "Table"."""
    token = token.strip("().,;:")
    if kind == "fig":
        match = re.match(r"(\d+)", token)
        return int(match.group(1)) if match else None
    return ROMAN.get(re.match(r"[IVX]*", token).group(0))


def main(pdf):
    floats, mentions = {}, {}
    words = []                                     # (page, column, y, first word of its line, spans, text)
    for page, width, x0, x1, y, line in lines(pdf):
        column, spans = (0 if x0 < width / 2 else 1), x1 - x0 > 0.6 * width
        words += [(page, column, y, i == 0, spans, w) for i, w in enumerate(line)]
    for i, (page, column, y, first, spans, word) in enumerate(words[:-1]):
        word, nxt = word.lstrip("("), words[i + 1][5]
        if word not in ("Fig.", "Figs.", "Table", "Tables", "TABLE"):
            continue
        kind = "fig" if word.startswith("Fig") else "tab"
        n = label(kind, nxt)
        if n is None:
            continue
        if first and (word == "TABLE" or (word == "Fig." and re.fullmatch(r"\d+\.", nxt))):
            floats.setdefault((kind, n), (page, -1 if spans else column, y))
        else:
            mentions.setdefault((kind, n), (page, column, y))
    failed = 0
    for key in sorted(floats):
        name = ("Fig. %d" if key[0] == "fig" else "Table %d") % key[1]
        where, first = floats[key], mentions.get(key)
        if first is None:
            print(f"{name}: never mentioned"); failed += 1; continue
        ok = first < where
        failed += not ok
        print(f"{name}: mention p{first[0]} col{first[1]} y{first[2]:.0f}, float p{where[0]} "
              f"{'both columns' if where[1] < 0 else 'col%d' % where[1]} y{where[2]:.0f}  {'ok' if ok else 'BEFORE MENTION'}")
    print("all floats after their first mention" if not failed else f"{failed} float(s) fail")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1]) else 0)
