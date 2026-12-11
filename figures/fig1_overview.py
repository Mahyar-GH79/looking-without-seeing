"""Figure 1: overview of the phase-resolved attention knockout (schematic, no data).

Inside one frame, a decoder-only VLM: image patches enter through the vision encoder as image
tokens, followed by the question tokens and the generated tokens; decoder layers 1, l (mid-depth)
and L carry one residual stream per token. Gold marks the image; question tokens are brown, and
the gold outline marks the question-token states that hold the image content from mid-depth on.
Attention reads are arcs (dashed = severed, solid = kept) and numbered badges name the knockout.
On the right, one card per condition gives its attention mask and the outcome on one MMStar item
(InternVL3-2B; the item image is fetched from the Hub on first use).

Fonts: Times New Roman .ttf files (set TNR_FONT_DIR if they are not in the default location;
otherwise a serif fallback is used and text fitting may differ slightly).

Output: outputs/figures/main_fig0_overview.{pdf,png}

Usage:
    python figures/fig1_overview.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle, Polygon
from matplotlib.font_manager import FontProperties
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("FIG_OUT") or os.path.join(HERE, "..", "outputs", "figures")
os.makedirs(OUT, exist_ok=True)
IMG = os.path.join(OUT, "mmstar-0.jpg")      # the MMStar item shown on the condition cards
if not os.path.exists(IMG):                   # fetched once from the Hub, as in analysis/make_qual_boxes.py
    import sys
    sys.path.insert(0, os.path.join(HERE, "..", "src"))
    import data as D
    _ex = next(e for e in D.load("mmstar") if e["index"] == "mmstar-0")
    _im = _ex["image"].convert("RGB")
    _im.thumbnail((900, 900))
    _im.save(IMG, quality=88)

RED, BLACK, BROWN, GOLD, WHITE = "#B3141B", "#111111", "#6B3A12", "#D9A400", "#FFFFFF"
GREEN = "#1E7B4D"                            # correct-answer check marks (as in the appendix examples)
DARK_BROWN = "#2E1503"                       # ring of the question-token nodes, darker than their fill
TNR = os.environ.get("TNR_FONT_DIR", "/usr/share/fonts/truetype/msttcorefonts/")   # Times New Roman .ttf


def _tnr(fname, **fallback):
    """Times New Roman from TNR_FONT_DIR, or a serif fallback when the .ttf files are not installed."""
    p = os.path.join(TNR, fname)
    return FontProperties(fname=p) if os.path.exists(p) else FontProperties(family="serif", **fallback)


F = {"r": _tnr("Times_New_Roman.ttf"),
     "b": _tnr("Times_New_Roman_Bold.ttf", weight="bold"),
     "i": _tnr("Times_New_Roman_Italic.ttf", style="italic"),
     "bi": _tnr("Times_New_Roman_Bold_Italic.ttf", weight="bold", style="italic"),
     "sym": FontProperties(family="DejaVu Sans")}
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

W, Y0, Y1 = 700, 49, 350             # canvas units: 1 unit = 0.01 inch (figure is 7.0 x 3.01 in)
fig = plt.figure(figsize=(W / 100, (Y1 - Y0) / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(Y0, Y1); ax.set_aspect("equal"); ax.axis("off")
RENDER = fig.canvas.get_renderer()


# ------------------------------------------------------------------ primitives
# Every primitive is drawn through a wrapper that also records it; fig1_overview_pptx.py rebuilds the
# figure from this record as native, editable PowerPoint shapes.
SHAPES, IMAGES = [], []


def _rec(kind, z, **kw):
    SHAPES.append(dict(kind=kind, z=float(z), idx=len(SHAPES), **kw))


def rect(xy, w, h, fc="none", ec="none", lw=0.0, zorder=2):
    ax.add_patch(Rectangle(xy, w, h, fc=fc, ec=ec, lw=lw, zorder=zorder))
    _rec("rect", zorder, x=xy[0], y=xy[1], w=w, h=h, fc=fc, ec=ec, lw=lw)


def polyline(xs, ys, color=BLACK, lw=1.0, ls="-", zorder=3, solid_capstyle="round"):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=zorder, solid_capstyle=solid_capstyle)
    _rec("line", zorder, xs=list(map(float, xs)), ys=list(map(float, ys)), color=color, lw=lw, dashed=ls != "-")


def poly(pts, fc, ec="none", lw=0.0, zorder=5):
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=zorder))
    _rec("poly", zorder, pts=[[float(a), float(b)] for a, b in pts], fc=fc, ec=ec, lw=lw)


def image(a, extent, zorder=4, interpolation="lanczos"):
    ax.imshow(a, extent=extent, zorder=zorder, interpolation=interpolation)
    IMAGES.append(np.ascontiguousarray(a))
    _rec("image", zorder, x0=extent[0], x1=extent[1], y0=extent[2], y1=extent[3], img=len(IMAGES) - 1)


def width(s, size, font):
    """Rendered width of a string, in canvas units."""
    t = ax.text(0, 0, s, fontproperties=F[font], fontsize=size)
    w = t.get_window_extent(RENDER).width * 100 / fig.dpi
    t.remove()
    return w


def text(x, y, s, size=7, font="r", color=BLACK, ha="center", va="center", z=10, maxw=None):
    """Text that shrinks (never below 5 pt) until it fits maxw."""
    if maxw is not None:
        while size > 5.0 and width(s, size, font) > maxw:
            size -= 0.1
    t = ax.text(x, y, s, fontproperties=F[font], fontsize=size, color=color, ha=ha, va=va, zorder=z)
    _rec("text", z, x=x, y=y, s=s, size=size, font=font, color=color, ha=ha, va=va, w=width(s, size, font))
    return t


def box(x, y, w, h, ec=BLACK, fc=WHITE, lw=1.0, r=3.0, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                ec=ec, fc=fc, lw=lw, zorder=z))
    _rec("rrect", z, x=x, y=y, w=w, h=h, r=r, fc=fc, ec=ec, lw=lw)


def tab(x, y, w, h, label, fc, size=7.2, tc=WHITE, r=2.5, font="b", z=6):
    box(x, y, w, h, ec=fc, fc=fc, lw=0.8, r=r, z=z)
    text(x + w / 2, y + h / 2 - 0.3, label, size=size, font=font, color=tc, z=z + 1, maxw=w - 4)


def probe(x, y, label, size=6.4, h=11, anchor="center", z=14, maxw=None):
    """Analysis tag: white box, black border, bold-italic text. Returns its bounding box."""
    w = width(label, size, "bi") + 8
    if maxw is not None and w > maxw:
        w = maxw
    x0 = x - w / 2 if anchor == "center" else (x if anchor == "left" else x - w)
    box(x0, y - h / 2, w, h, ec=BLACK, fc=WHITE, lw=1.1, r=2.2, z=z)
    text(x0 + w / 2, y - 0.3, label, size=size, font="bi", z=z + 1, maxw=w - 8)
    return x0, y - h / 2, w, h


def circle(x, y, r, fc, ec, lw, z):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z))
    _rec("circle", z, x=x, y=y, r=r, fc=fc, ec=ec, lw=lw)


def node(x, y, fc, ec, r=4.6, lw=1.1, z=7):
    circle(x, y, r, fc, ec, lw, z)


def arrow(p0, p1, color=BLACK, lw=1.0, rad=0.0, style="-|>", ls="-", z=5, ms=6):
    ax.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}", arrowstyle=style,
                                 color=color, lw=lw, linestyle=ls, zorder=z, mutation_scale=ms,
                                 shrinkA=0, shrinkB=0, capstyle="round", joinstyle="round"))
    (x0, y0), (x1, y1) = p0, p1
    c = ((x0 + x1) / 2 + rad * (y1 - y0), (y0 + y1) / 2 - rad * (x1 - x0))   # arc3 control point
    _rec("arrow", z, p0=list(p0), p1=list(p1), c=list(c), color=color, lw=lw, dashed=ls != "-",
         head=style != "-")


def badge(x, y, num, fc, tc=WHITE, ring=WHITE, r=5.4, z=12):
    circle(x, y, r, fc, ring, 1.0, z)
    text(x, y - 0.35, num, size=6.8 * min(1.0, r / 5.4 + 0.12), font="b", color=tc, z=z + 1)


def arc_apex(p0, p1, rad):
    """Midpoint of an arc3 connection (quadratic Bezier)."""
    (x0, y0), (x1, y1) = p0, p1
    cx, cy = (x0 + x1) / 2 + rad * (y1 - y0), (y0 + y1) / 2 - rad * (x1 - x0)
    return 0.25 * x0 + 0.5 * cx + 0.25 * x1, 0.25 * y0 + 0.5 * cy + 0.25 * y1


def rad_for(p0, p1, height):
    """arc3 rad giving a symmetric arc whose apex sits `height` above the chord."""
    return -2.0 * height / abs(p1[0] - p0[0])


def row(widths, x_start, gap):
    xs, x = [], x_start
    for w in widths:
        xs.append(x + w / 2)
        x += w + gap
    return xs


def mask(x0, y0, cs, cut_rows, cut_cols, cut_col):
    """Attention mask, rows = queries, columns = keys, over the sequence I I T T G G.
    Every read is one small square, black when kept and in the knockout's colour when severed;
    future positions are left blank; coloured margins give the token type."""
    seg = [GOLD, GOLD, BROWN, BROWN, RED, RED]
    for qi in range(6):
        for kj in range(qi + 1):
            cx, cy = x0 + 4 + kj * cs, y0 + (5 - qi) * cs
            s = cs * 0.5                                   # kept and severed reads: same square
            col_ = cut_col if (qi in cut_rows and kj in cut_cols) else BLACK
            rect((cx + (cs - 0.9 - s) / 2, cy + (cs - 0.9 - s) / 2), s, s, fc=col_, ec=col_, lw=0, zorder=4)
    for k, sc in enumerate(seg):
        rect((x0 + 4 + k * cs, y0 + 6 * cs + 0.6), cs - 0.9, 2.4, fc=sc, ec=sc, lw=0, zorder=4)
        rect((x0 + 0.4, y0 + (5 - k) * cs), 2.4, cs - 0.9, fc=sc, ec=sc, lw=0, zorder=4)
    rect((x0 + 3.2, y0 - 0.8), 6 * cs + 0.7, 6 * cs + 0.7, fc="none", ec=BLACK, lw=0.7, zorder=4)
    text(x0 - 6.2, y0 + 3 * cs - 0.5, "Q", size=6.8, font="b")
    text(x0 + 4 + 3 * cs - 0.5, y0 + 6 * cs + 7.2, "K", size=6.8, font="b")


# ------------------------------------------------------------------ geometry
VX, VY, VW, VH = 6, 110, 452, 236                       # VLM frame
img_x = [88, 112, 136, 160]
txt_tok, txt_w = ["Which", "option", "…", "A:", "…", "D:"], [27, 27, 18, 18, 18, 18]
txt_x = row(txt_w, 180, 3.5)
gen_tok, gen_w = ["The", "…", "Answer", "A"], [22, 18, 34, 20]
gen_x = row(gen_w, txt_x[-1] + 9 + 23, 3.5)
TOK_Y, TOK_H = 150, 18
L1, LM, LL = 189, 225, 276                            # node rows of layers 1, l, L
BAND_X, BAND_W = 16, 434
ARC_H = 13

im = Image.open(IMG).convert("RGB")
iw, ih = im.size
crop = im.crop(((iw - ih * 4 // 3) // 2, 0, (iw + ih * 4 // 3) // 2, ih)) if iw / ih > 4 / 3 else im
arr = np.asarray(crop)

# ------------------------------------------------------------------ VLM frame and header legend
box(VX, VY, VW, VH, ec=BLACK, fc=WHITE, lw=2.0, r=6, z=1)
tab(VX + 8, VY + VH - 18, 150, 14, "Vision–language model", BLACK, size=7.8)
lx, ly = VX + 168, VY + VH - 11
node(lx + 4, ly, GOLD, BLACK, r=3.8, lw=1.1)
text(lx + 11, ly - 0.3, "visual content", size=6.4, ha="left")
x_ = lx + 11 + width("visual content", 6.4, "r") + 9
polyline([x_, x_ + 17], [ly, ly], color=BLACK, lw=1.3, ls=(0, (3.2, 1.6)), zorder=8)
text(x_ + 21, ly - 0.3, "read severed", size=6.4, ha="left")
x_ = x_ + 21 + width("read severed", 6.4, "r") + 9
polyline([x_, x_ + 17], [ly, ly], color=BLACK, lw=1.4, zorder=8)
text(x_ + 21, ly - 0.3, "read kept", size=6.4, ha="left")

# note: both knockouts act at every layer and head (each read is drawn at one layer for legibility)
NY, NH = 316, 14                                       # centre and height of the note box
NS = 6.5
parts = [("icon", None), ("t", "Knockouts"), ("b", "1"), ("t", "and"), ("b", "2"),
         ("t", "act at every layer and every head")]
pw_ = {"icon": 13, "b": 10.5}
nw = sum(pw_.get(k, width(v, NS, "b") + 3) for k, v in parts) + 10
box(BAND_X, NY - NH / 2, nw, NH, ec=BLACK, fc=WHITE, lw=1.2, r=2.5, z=6)
x = BAND_X + 5
for k, v in parts:
    if k == "icon":                                    # red danger sign: filled triangle, white "!"
        poly([(x, NY - 4.6), (x + 10.4, NY - 4.6), (x + 5.2, NY + 4.8)], fc=RED, ec=RED, lw=0.6, zorder=8)
        text(x + 5.2, NY - 1.0, "!", size=6.6, font="b", color=WHITE, z=9)
        x += pw_["icon"]
    elif k == "b":
        badge(x + 5.0, NY, v, BROWN if v == "1" else RED, r=4.6, z=8)
        x += pw_["b"]
    else:
        text(x, NY - 0.3, v, size=NS, font="b", ha="left", z=8)
        x += width(v, NS, "b") + 3

# decoder bands
for yb, hb, lab, font in ((L1 - 12, 24, "Layer 1", "b"), (LM - 9, 34, "Layer ℓ", "bi"),
                          (LL - 9, 34, "Layer L", "b")):
    box(BAND_X, yb, BAND_W, hb, ec=BLACK, fc=WHITE, lw=1.0, r=4, z=2)
    tab(BAND_X + 4, yb + hb / 2 - 7, 38, 14, lab, BLACK, size=6.9, font=font)
GAP1, GAP2 = (L1 + 12 + LM - 9) / 2, (LM + 25 + LL - 9) / 2   # centres of the gaps between bands
for yy in (GAP1, GAP2):
    text(BAND_X + 23, yy, "⋮", size=8.0, font="sym")

# residual streams
for xs, col in ((img_x, GOLD), (txt_x, BROWN), (gen_x, RED)):
    for x in xs:
        polyline([x, x], [TOK_Y + TOK_H, LL], color=col, lw=1.0, zorder=3, solid_capstyle="round")

# nodes: image gold, question brown at every layer (gold stays reserved for the image); the gold outline
# and tab at layer l mark the question states that hold the image content
for x in img_x:
    for y in (L1, LM, LL):
        node(x, y, GOLD, BLACK)
for x in txt_x:
    for y in (L1, LM, LL):
        node(x, y, BROWN, DARK_BROWN, lw=1.4)
for i, x in enumerate(gen_x):
    for y in (L1, LM, LL):
        node(x, y, RED if (i == len(gen_x) - 1 and y == LL) else WHITE, RED, lw=1.3)

# the question-token states that hold the image (gold outline + tab), probed by state corruption
ox0, ox1 = txt_x[0] - 9.5, txt_x[-1] + 9.5
box(ox0, LM - 8.5, ox1 - ox0, 17, ec=GOLD, fc="none", lw=2.2, r=6, z=6.5)
tab(ox0, GAP2 - 6, ox1 - ox0, 12, "image content carried by question states", GOLD, size=6.5, tc=BLACK, z=13)
px0, py0, pw, ph = probe(ox1 + 6, GAP2, "State corruption", anchor="left")
arrow((px0 + pw / 2, py0), (ox1 + 0.2, LM), lw=1.0, rad=-0.35, ms=5, z=13)   # middle of the box's right side

# logit-lens readout on the answer column
probe(BAND_X + BAND_W - 2, GAP1, "Logit lens", anchor="right")

# layer l, prompt phase: image -> question reads, severed by knockout 1
for xs, xd in ((img_x[1], txt_x[3]), (img_x[3], txt_x[5])):
    p0, p1 = (xs, LM + 4.6), (xd, LM + 4.6)
    arrow(p0, p1, color=BROWN, lw=1.3, rad=rad_for(p0, p1, ARC_H - 1), ls=(0, (3.2, 1.6)), z=8, ms=7)
p0, p1 = (img_x[1], LM + 4.6), (txt_x[3], LM + 4.6)
ax_, ay_ = arc_apex(p0, p1, rad_for(p0, p1, ARC_H - 1))
badge(ax_, ay_, "1", BROWN)

# layer L, generation phase: image -> answer severed by knockouts 1 and 2; question -> answer kept
p0, p1 = (img_x[2], LL + 4.6), (gen_x[-1], LL + 4.6)
r_ = rad_for(p0, p1, ARC_H)
arrow(p0, p1, color=RED, lw=1.3, rad=r_, ls=(0, (3.2, 1.6)), z=8, ms=7)
bx, by = arc_apex(p0, p1, r_)
badge(bx - 6.5, by, "1", BROWN)
badge(bx + 6.5, by, "2", RED)
p0, p1 = (txt_x[5], LL + 4.6), (gen_x[-1] - 1, LL + 4.6)
arrow(p0, p1, color=RED, lw=1.6, rad=rad_for(p0, p1, ARC_H - 7), z=8, ms=7)

# token row
for k, x in enumerate(img_x):                      # image tokens = the actual 2x2 patches
    r, c = divmod(k, 2)
    hh, ww = arr.shape[0] // 2, arr.shape[1] // 2
    image(arr[r * hh:(r + 1) * hh, c * ww:(c + 1) * ww], extent=(x - 9, x + 9, TOK_Y, TOK_Y + TOK_H),
              zorder=6, interpolation="lanczos")
    rect((x - 9, TOK_Y), 18, TOK_H, fc="none", ec=GOLD, lw=1.6, zorder=7)
for x, t, w in zip(txt_x, txt_tok, txt_w):
    box(x - w / 2, TOK_Y, w, TOK_H, ec=BROWN, fc=WHITE, lw=1.2, r=2.5, z=6)
    text(x, TOK_Y + TOK_H / 2, t, size=6.6, font="b", color=BROWN, maxw=w - 3)
for i, (x, t, w) in enumerate(zip(gen_x, gen_tok, gen_w)):
    last = i == len(gen_x) - 1
    box(x - w / 2, TOK_Y, w, TOK_H, ec=RED, fc=RED if last else WHITE, lw=1.2, r=2.5, z=6)
    text(x, TOK_Y + TOK_H / 2, t, size=6.8, font="b", color=WHITE if last else RED, maxw=w - 3)

# vision encoder, text embedding, decoding, LM head (inside the frame)
icx = (img_x[0] + img_x[-1]) / 2
tab(img_x[0] - 10, 122, img_x[-1] - img_x[0] + 20, 15, "Vision encoder", GOLD, size=7.0, tc=BLACK)
arrow((icx, 137), (icx, TOK_Y - 0.4), lw=1.1)          # from the middle of the encoder
tcx = (txt_x[0] - txt_w[0] / 2 + txt_x[-1] + txt_w[-1] / 2) / 2
tab(txt_x[0] - txt_w[0] / 2, 122, txt_x[-1] - txt_x[0] + (txt_w[0] + txt_w[-1]) / 2, 15, "Text embedding", BROWN, size=7.0)
arrow((tcx, 137), (tcx, TOK_Y - 0.4), lw=1.1)
gcx = (gen_x[0] - gen_w[0] / 2 + gen_x[-1] + gen_w[-1] / 2) / 2
tab(gen_x[0] - gen_w[0] / 2, 122, gen_x[-1] - gen_x[0] + (gen_w[0] + gen_w[-1]) / 2, 15,
    "Decoding: answer or caption", RED, size=7.0)
arrow((gcx, 137), (gcx, TOK_Y - 0.4), lw=1.1)
tab(gen_x[0] - 11, 309, gen_x[-1] - gen_x[0] + 21, 14, "LM head", BLACK, size=7.0)
arrow((gen_x[-1], LL + 4.6), (gen_x[-1], 308.6), lw=1.1)

# ------------------------------------------------------------------ inputs (below the frame)
IH = 53                                                # input row: y 53..106, same as the question box
IWd = IH * 4 / 3
ix0 = icx - IWd / 2
image(arr, extent=(ix0, ix0 + IWd, 53, 106), zorder=4, interpolation="lanczos")
rect((ix0, 53), IWd, IH, fc="none", ec=GOLD, lw=1.8, zorder=5)
polyline([ix0 + IWd / 2, ix0 + IWd / 2], [53, 106], color=GOLD, lw=1.4, zorder=5)
polyline([ix0, ix0 + IWd], [53 + IH / 2, 53 + IH / 2], color=GOLD, lw=1.4, zorder=5)
arrow((icx, 106.2), (icx, 121.6), lw=1.1)              # middle of the image -> middle of the encoder

qx0, qx1 = txt_x[0] - 16, txt_x[-1] + 14
box(qx0, 53, qx1 - qx0, 53, ec=BROWN, fc=WHITE, lw=1.3, r=3, z=4)
QW = qx1 - qx0 - 9
text(qx0 + 5, 99.8, "Which option describes the object", size=6.6, font="b", color=BROWN, ha="left", maxw=QW)
text(qx0 + 5, 91.6, "relationship in the image correctly?", size=6.6, font="b", color=BROWN, ha="left", maxw=QW)
QS = min(6.2, *[6.2 if width(l, 6.2, "r") <= QW else 6.2 * QW / width(l, 6.2, "r") for l in (
    "A: The suitcase is on the book.", "B: The suitcase is beneath the cat.",
    "C: The suitcase is beneath the bed.", "D: The suitcase is beneath the book.")])
for k, line in enumerate(("A: The suitcase is on the book.", "B: The suitcase is beneath the cat.",
                          "C: The suitcase is beneath the bed.", "D: The suitcase is beneath the book.")):
    text(qx0 + 5, 81.6 - k * 7.6, line, size=QS, ha="left")
arrow((tcx, 106.2), (tcx, 121.6), lw=1.1)

# attention-mask legend: one horizontal strip under the frame and the cards
gx0, gx1, gyc, gh = qx1 + 10, 480 + 214, 79.5, 22
box(gx0, gyc - gh / 2, gx1 - gx0, gh, ec=BLACK, fc=WHITE, lw=1.3, r=3, z=4)
tw_ = width("Attention mask", 6.7, "b") + 9
tab(gx0 + 5, gyc - 6, tw_, 12, "Attention mask", BLACK, size=6.7)
ITEMS = [("bar", GOLD, "image"), ("bar", BROWN, "question"), ("bar", RED, "generated"), ("sep", None, ""),
         ("dot", BLACK, "read kept"), ("cut", BROWN, "read cut by"), ("cut", RED, "read cut by")]


def item_w(kind, lab, sz):
    if kind == "sep":
        return 7
    return {"bar": 9, "dot": 6.5, "cut": 6.5}[kind] + width(lab, sz, "r") + (10.5 if kind == "cut" else 0) + 5


LS = 6.4
avail = gx1 - (gx0 + 5 + tw_ + 7) - 5
while LS > 5.0 and sum(item_w(k, l, LS) for k, _, l in ITEMS) > avail:
    LS -= 0.1
x = gx0 + 5 + tw_ + 7
for kind, col, lab in ITEMS:
    if kind == "sep":
        polyline([x + 1, x + 1], [gyc - 5.5, gyc + 5.5], color=BLACK, lw=0.9, zorder=5)
        x += 7
        continue
    if kind == "bar":
        rect((x, gyc - 1.6), 7.5, 3.2, fc=col, ec=col, lw=0, zorder=5)
        x += 9
    elif kind == "dot":
        rect((x + 0.8, gyc - 1.7), 3.4, 3.4, fc=col, ec=col, lw=0, zorder=5)
        x += 6.5
    else:
        rect((x + 0.8, gyc - 1.7), 3.4, 3.4, fc=col, ec=col, lw=0, zorder=5)
        x += 6.5
    text(x, gyc - 0.3, lab, size=LS, ha="left")
    x += width(lab, LS, "r")
    if kind == "cut":
        badge(x + 5.6, gyc, "1" if col == BROWN else "2", col, r=4.5)
        x += 10.5
    x += 5

# ------------------------------------------------------------------ condition cards (right)
CX, CW, CH, CG = 489, 205, 76, 4
cards = [
    dict(title="With the image", col=BLACK, num=None, cut_rows=(), cut_cols=(), ans="A", ok=True,
         quote=("\u201c\u2026the suitcase and the open magazine", "underneath it\u2026 Answer: A\u201d"),
         note="every attention read intact", tag=None),
    dict(title="Blind during generation", col=RED, num="2", cut_rows=(4, 5), cut_cols=(0, 1), ans="A", ok=True,
         quote=("\u201c\u2026the suitcase appears to be resting", "on the book\u2026 Answer: A\u201d"),
         note=None, tag="Delayed blinding: same cut, later step"),
    dict(title="Blind at the prompt", col=BROWN, num="1", cut_rows=(2, 3, 4, 5), cut_cols=(0, 1), ans="D", ok=False,
         quote=("\u201cTo determine the object relationship,", "let\u2019s analyze\u2026 Answer: D\u201d"),
         note="the image is never integrated", tag=None),
]
for k, c in enumerate(cards):
    y, col = Y1 - 4 - CH - k * (CH + CG), c["col"]
    c["y"] = y
    box(CX, y, CW, CH, ec=col, fc=WHITE, lw=1.6, r=4, z=2)
    box(CX, y + CH - 15, CW, 15, ec=col, fc=col, lw=1.6, r=4, z=3)
    rect((CX + 0.8, y + CH - 15), CW - 1.6, 6, fc=col, ec=col, lw=0, zorder=3)
    tx0 = CX + 8
    if c["num"]:
        badge(CX + 11, y + CH - 7.5, c["num"], WHITE, tc=col, ring=WHITE, r=5.0)
        tx0 = CX + 21
    text(tx0, y + CH - 7.8, c["title"], size=7.7, font="b", color=WHITE, ha="left", z=6, maxw=CW - (tx0 - CX) - 6)
    mask(CX + 11, y + 7, 6.6, c["cut_rows"], c["cut_cols"], c["col"])
    tx, TW = CX + 66, CW - 71
    wa = width("Answer:", 7.6, "b")
    text(tx, y + 48.5, "Answer:", size=7.6, font="b", ha="left")
    text(tx + wa + 3, y + 48.5, c["ans"], size=8.4, font="b", ha="left")
    text(tx + wa + 3 + width(c["ans"], 8.4, "b") + 3, y + 49.0, "\u2713" if c["ok"] else "\u2717",
         size=8.0, font="sym", color=GREEN if c["ok"] else RED, ha="left")
    text(tx, y + 38.5, c["quote"][0], size=6.3, font="i", ha="left", maxw=TW)
    text(tx, y + 30.5, c["quote"][1], size=6.3, font="i", ha="left", maxw=TW)
    if c["note"]:
        text(tx, y + 18.5, c["note"], size=6.6, font="b", color=c["col"], ha="left", maxw=TW)
    if c["tag"]:
        probe(tx, y + 18.5, c["tag"], size=6.3, h=11, anchor="left", z=5, maxw=TW)

# LM head feeds the cards
spine_x = 465
polyline([gen_x[-1] + 10.5, spine_x], [316, 316], color=BLACK, lw=1.2, zorder=3, solid_capstyle="round")
polyline([spine_x, spine_x], [cards[-1]["y"] + 34, 316], color=BLACK, lw=1.2, zorder=3, solid_capstyle="round")
for c in cards:
    arrow((spine_x, c["y"] + 34), (CX - 0.6, c["y"] + 34), lw=1.3, ms=7)

import json
ASSETS = os.path.join(OUT, "main_fig0_overview_assets")
os.makedirs(ASSETS, exist_ok=True)
for k, a in enumerate(IMAGES):
    Image.fromarray(a).save(os.path.join(ASSETS, f"img{k}.png"))
json.dump({"W": W, "Y0": Y0, "Y1": Y1, "shapes": SHAPES}, open(os.path.join(ASSETS, "shapes.json"), "w"))
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"main_fig0_overview.{ext}"), dpi=300 if ext == "png" else None,
                facecolor=WHITE)
print("saved main_fig0_overview.{pdf,png}")
