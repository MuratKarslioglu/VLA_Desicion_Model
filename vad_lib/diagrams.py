"""Not defterleri için matplotlib ile akış diyagramı ve sahne çizicileri (ek yazılım gerekmez)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from . import GRID

PALETTE = {"girdi": "#dbeafe", "islem": "#fef3c7", "model": "#dcfce7", "cikti": "#fce7f3",
           "olcum": "#e9d5ff", "not": "#f1f5f9"}


def _box(ax, x, y, w, h, text, color, fontsize=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#334155", lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, wrap=True)


def _arrow(ax, p0, p1, text=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14, lw=1.4,
                                 color="#334155", connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 0.12, text, ha="center", fontsize=8,
                color="#475569")


def draw_pipeline(steps, title=None, figsize=None, fontsize=10):
    """Yatay akış: steps = [(metin, tür), ...]. tür: girdi|islem|model|cikti|olcum|not."""
    n = len(steps)
    fig, ax = plt.subplots(figsize=figsize or (2.1 * n, 2.0))
    w, gap = 1.6, 0.55
    for i, (text, kind) in enumerate(steps):
        x = i * (w + gap)
        _box(ax, x, 0, w, 1.0, text, PALETTE[kind], fontsize)
        if i < n - 1:
            _arrow(ax, (x + w, 0.5), (x + w + gap, 0.5))
    ax.set_xlim(-0.2, n * (w + gap) - gap + 0.2)
    ax.set_ylim(-0.3, 1.5 if title else 1.3)
    if title:
        ax.text((n * (w + gap) - gap) / 2, 1.25, title, ha="center", fontsize=12, weight="bold")
    ax.axis("off")
    return fig


def draw_graph(nodes: dict, edges: list, title=None, figsize=(10, 5), fontsize=10, box=(1.7, 0.8)):
    """Serbest yerleşimli diyagram. nodes[ad] = (x, y, metin, tür); edges = [(a, b, etiket)]."""
    fig, ax = plt.subplots(figsize=figsize)
    w, h = box
    for name, (x, y, text, kind) in nodes.items():
        _box(ax, x - w / 2, y - h / 2, w, h, text, PALETTE[kind], fontsize)
    for a, b, *rest in edges:
        (xa, ya, *_), (xb, yb, *_) = nodes[a], nodes[b]
        dx, dy = xb - xa, yb - ya
        norm = max(abs(dx) / (w / 2 + 0.05), abs(dy) / (h / 2 + 0.05), 1e-6)
        p0 = (xa + dx / norm, ya + dy / norm)
        norm2 = norm
        p1 = (xb - dx / norm2, yb - dy / norm2)
        _arrow(ax, p0, p1, rest[0] if rest else None)
    xs = [v[0] for v in nodes.values()]
    ys = [v[1] for v in nodes.values()]
    ax.set_xlim(min(xs) - w, max(xs) + w)
    ax.set_ylim(min(ys) - h, max(ys) + h + (0.4 if title else 0))
    if title:
        ax.text((min(xs) + max(xs)) / 2, max(ys) + h, title, ha="center", fontsize=12, weight="bold")
    ax.axis("off")
    return fig


def overlay_grid(ax, image, hazards=None, chosen=None, best=None, grid: int = GRID, title=None):
    """Görüntü üstüne ızgara, hücre tehlikeleri ve seçimleri çizer."""
    size = image.shape[0] if image.ndim == 3 and image.shape[2] == 3 else image.shape[-1]
    img = image if image.shape[-1] == 3 else image.transpose(1, 2, 0)
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    step = img.shape[0] / grid
    for k in range(1, grid):
        ax.axhline(k * step - 0.5, color="white", lw=1, alpha=0.8)
        ax.axvline(k * step - 0.5, color="white", lw=1, alpha=0.8)
    for cell in range(grid * grid):
        r, c = divmod(cell, grid)
        if hazards is not None:
            ax.text(c * step + step / 2, r * step + 7, f"{hazards[cell]:.2f}", color="yellow",
                    ha="center", fontsize=8, weight="bold")
        if best is not None and cell == best:
            ax.add_patch(Rectangle((c * step - 0.5, r * step - 0.5), step, step, fill=False,
                                   ec="lime", lw=3))
        if chosen is not None and cell == chosen:
            ax.add_patch(Rectangle((c * step + 2, r * step + 2), step - 4, step - 4, fill=False,
                                   ec="red", lw=2, ls="--"))
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
