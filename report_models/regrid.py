"""Rearrange the very wide multi-panel notebook figures into 2 rows so they read larger on a slide."""
import sys
import numpy as np
from PIL import Image


def split_cols(im, n):
    a = np.asarray(im.convert("L"))
    white = (a > 245).all(axis=0)
    W = a.shape[1]; cuts = [0]
    for k in range(1, n):
        target = int(W * k / n); win = int(W * 0.06)
        cand = [x for x in range(target - win, target + win) if white[x]]
        cuts.append(min(cand, key=lambda x: abs(x - target)) if cand else target)
    cuts.append(W)
    return [im.crop((cuts[i], 0, cuts[i + 1], im.height)) for i in range(n)]


def grid(panels, per_row):
    rows = [panels[i:i + per_row] for i in range(0, len(panels), per_row)]
    cw = max(p.width for p in panels); ch = max(p.height for p in panels)
    out = Image.new("RGB", (cw * per_row, ch * len(rows)), "white")
    for r, row in enumerate(rows):
        off = (per_row - len(row)) * cw // 2
        for c, p in enumerate(row):
            out.paste(p, (off + c * cw + (cw - p.width) // 2, r * ch))
    return out


src, dst, n, per_row = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
grid(split_cols(Image.open(src).convert("RGB"), n), per_row).save(dst)
