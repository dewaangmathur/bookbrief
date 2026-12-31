"""
Builds the fonts embedded in the PDF export (frontend/fonts/BookBriefSerif-*.ttf).

Gelasio (looks like Georgia) has no Greek, Cyrillic or symbols, and jsPDF cannot
switch fonts inside a line. So the missing glyphs are copied into it from Noto.
All sources use the SIL Open Font License. Only needed to rebuild the fonts:

    pip install fonttools brotli
    npm install @fontsource/noto-serif @fontsource/noto-sans-math @fontsource/noto-sans-symbols-2
    python tools/build_pdf_fonts.py <folder with Gelasio[wght].ttf> <node_modules> frontend/fonts
"""
import os
import sys

from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

NOTO_SERIF = ("greek", "greek-ext", "cyrillic", "cyrillic-ext", "math", "latin-ext", "vietnamese")
SYMBOLS = ("noto-sans-math/files/noto-sans-math-math-400-normal.woff2",
           "noto-sans-symbols-2/files/noto-sans-symbols-2-symbols-400-normal.woff2")
STYLES = (("Regular", "Gelasio[wght].ttf", 400, "normal"),
          ("Bold",    "Gelasio[wght].ttf", 700, "normal"),
          ("Italic",  "Gelasio-Italic[wght].ttf", 400, "italic"))
# Superscripts/letterlike, arrows, maths, technical, shapes, misc symbols, dingbats
SYMBOL_RANGES = ((0x2070, 0x209F), (0x2100, 0x22FF), (0x2300, 0x23FF),
                 (0x25A0, 0x27BF), (0x27E8, 0x27E9))


def add_missing(font, source, allowed=None):
    """Copy glyphs for characters that `font` lacks from `source`."""
    scale = font["head"].unitsPerEm / source["head"].unitsPerEm
    glyphs, cmap = source.getGlyphSet(), font.getBestCmap()
    order, added = list(font.getGlyphOrder()), 0
    for code, name in source.getBestCmap().items():
        if code in cmap or code > 0xFFFF or (allowed and not allowed(code)):
            continue
        shape = DecomposingRecordingPen(glyphs)
        glyphs[name].draw(shape)
        pen = TTGlyphPen(None)
        shape.replay(TransformPen(Cu2QuPen(pen, 1.0), (scale, 0, 0, scale, 0, 0)))
        new = f"uni{code:04X}.noto"
        glyph = pen.glyph()
        order.append(new)
        font.setGlyphOrder(order)
        font["glyf"].glyphs[new] = glyph
        font["glyf"].glyphOrder = order
        glyph.recalcBounds(font["glyf"])
        font["hmtx"][new] = (round(glyphs[name].width * scale), getattr(glyph, "xMin", 0))
        for table in font["cmap"].tables:
            if table.isUnicode():
                table.cmap[code] = new
        added += 1
    return added


def build(gelasio, node_modules, out):
    noto = os.path.join(node_modules, "@fontsource")
    for style, file, weight, slope in STYLES:
        font = instantiateVariableFont(TTFont(os.path.join(gelasio, file)), {"wght": weight})
        for tag in ("GSUB", "GPOS", "GDEF", "STAT", "DSIG", "fpgm", "prep", "cvt ", "gasp"):
            if tag in font:
                del font[tag]  # layout features and hinting, not used by jsPDF
        for name in font["glyf"].keys():
            font["glyf"][name].removeHinting()
        added = 0
        for subset in NOTO_SERIF:
            path = f"noto-serif/files/noto-serif-{subset}-{weight}-{slope}.woff2"
            added += add_missing(font, TTFont(os.path.join(noto, path)))
        in_range = lambda c: any(a <= c <= b for a, b in SYMBOL_RANGES)
        for path in SYMBOLS:
            added += add_missing(font, TTFont(os.path.join(noto, path)), in_range)

        for record in font["name"].names:
            if record.nameID in (1, 3, 4, 6, 16):
                sep = "" if record.nameID == 6 else " "
                record.string = f"BookBrief{sep}Serif" + ("" if record.nameID in (1, 16) else f"-{style}")
        font["post"].formatType = 3.0
        target = os.path.join(out, f"BookBriefSerif-{style}.ttf")
        font.save(target)
        print(f"{target}: +{added} characters, {os.path.getsize(target) // 1024} KB")


if __name__ == "__main__":
    build(*sys.argv[1:4])
