"""Differentiable Gaussian bounding-box search with pluggable scorers.

The loop (from the proven reference solution): seed many candidate
boxes, coarse-score and keep well-separated survivors (NMS), then
gradient-ASCEND the box corners through a frozen differentiable scorer
while annealing sigma coarse-to-fine.

Two seeding modes:
  - "grid":    deterministic tiling over position x scale x aspect —
               exhaustive, never misses, cost grows with image area.
  - "shotgun": N random boxes (uniform position, log-uniform scale,
               random aspect) — constant budget on any image size.

A scorer maps crops (B, 1, out, out) -> scores (B,), differentiably.
Anything works: a recognizer logit, CLIP similarity, or the built-in
training-free scorers in `gbs.scorers`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from .crop import gaussian_crop

Scorer = Callable[[torch.Tensor], torch.Tensor]

# (sigma, steps): the reference's proven anneal, tuned at image size
# ~256; sigmas are scaled by min(H, W)/256 at runtime.
DEFAULT_SCHEDULE = ((4.0, 50), (2.5, 50), (1.5, 60), (0.9, 60),
                    (0.6, 50), (0.4, 50), (0.3, 40))


@dataclass
class BoxResult:
    box: tuple[float, float, float, float]   # x1, y1, x2, y2 (pixels)
    score: float

    def normalized(self, w: int, h: int) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 / w, y1 / h, x2 / w, y2 / h)


def _score(image2d, scorer, cx, cy, w, h, sigma, out, context,
           stretch):
    x1 = cx - w / 2
    y1 = cy - h / 2
    crop = gaussian_crop(image2d, x1, y1, x1 + w, y1 + h, sigma, out,
                         context, stretch)
    return scorer(crop)


def seeds_grid(H: int, W: int,
               scales: Sequence[float] = (0.09, 0.14, 0.20, 0.28),
               aspects: Sequence[tuple[float, float]] = ((1.0, 1.0),
                                                         (0.4, 1.0),
                                                         (1.0, 0.4)),
               stride_frac: float = 0.05) -> torch.Tensor:
    """Tiled grid mode: (N, 4) [cx, cy, w, h]. Scales are fractions of
    min(H, W); stride likewise, floored at 8 px."""
    base = float(min(H, W))
    stride = max(8.0, base * stride_frac)
    xs = torch.arange(stride / 2, W - stride / 4, stride)
    ys = torch.arange(stride / 2, H - stride / 4, stride)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx = gx.ravel()
    gy = gy.ravel()
    rows = []
    for s in scales:
        for wf, hf in aspects:
            rows.append(torch.stack([
                gx, gy,
                torch.full_like(gx, base * s * wf),
                torch.full_like(gx, base * s * hf)], dim=1))
    return torch.cat(rows)


def seeds_shotgun(H: int, W: int, n: int = 512,
                  scale_range: tuple[float, float] = (0.06, 0.5),
                  aspect_range: tuple[float, float] = (0.33, 3.0),
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """Random shotgun mode: (n, 4) [cx, cy, w, h]. Scale is log-uniform
    over fractions of min(H, W); aspect (w/h) log-uniform."""
    g = generator
    base = float(min(H, W))
    u = torch.rand(n, 4, generator=g)
    lo, hi = scale_range
    size = base * lo * (hi / lo) ** u[:, 0]
    alo, ahi = aspect_range
    aspect = alo * (ahi / alo) ** u[:, 1]
    w = size * aspect.sqrt()
    h = size / aspect.sqrt()
    cx = w / 2 + u[:, 2] * (W - w).clamp(min=1.0)
    cy = h / 2 + u[:, 3] * (H - h).clamp(min=1.0)
    return torch.stack([cx, cy, w, h], dim=1)


def _nms(seeds: torch.Tensor, scores: torch.Tensor,
         keep: int) -> torch.Tensor:
    order = torch.argsort(scores, descending=True)
    kept: list[int] = []
    for idx in order.tolist():
        px, py, pw, ph = (float(v) for v in seeds[idx])
        ok = True
        for j in kept:
            sx, sy, sw, sh = (float(v) for v in seeds[j])
            r = 0.5 * min(max(sw, sh), max(pw, ph))
            if (px - sx) ** 2 + (py - sy) ** 2 <= r * r:
                ok = False
                break
        if ok:
            kept.append(idx)
        if len(kept) >= keep:
            break
    return seeds[kept]


def search(image: torch.Tensor, scorer: Scorer, *,
           init: str | torch.Tensor = "grid",
           n_boxes: int = 512, refine_k: int = 12, out: int = 32,
           schedule: Sequence[tuple[float, int]] = DEFAULT_SCHEDULE,
           scales: Sequence[float] | None = None,
           min_size: float = 4.0, topk: int = 1, context: float = 0.0,
           stretch: bool = False, seed: int | None = 1234,
           trace: list | None = None,
           trace_every: int = 5) -> list[BoxResult]:
    """Find the box(es) maximizing `scorer` in `image`.

    image: (H, W) float tensor in [0, 1]; (C, H, W) also accepted
    (RGB scorers) — crops then come out (B, C, out, out).
    init: "grid" (tiled, exhaustive), "shotgun" (random, n_boxes), or
    an (N, 4) tensor of [cx, cy, w, h] seed boxes (e.g. from a
    saliency map or detector) to refine directly.
    context: surround fraction passed to the crop; match the scorer's
    expectation (gbs.scorers.blob defaults to 0.3). Pair blob-style
    scorers with stretch=True (see gaussian_crop).
    trace: pass a list to record the search trajectory for
    visualization — it receives dicts {"stage", "boxes" [cx,cy,w,h
    rows], ...}: the seed cloud once, the NMS survivors, then the
    refining population every `trace_every` optimizer steps.
    Returns `topk` BoxResults, best first, NMS-separated.
    """

    def snap(stage, **kw):
        if trace is not None:
            trace.append({"stage": stage,
                          "boxes": torch.stack([cx, cy, w, h],
                                               dim=1).detach().cpu()
                          .tolist() if stage == "refine" else
                          kw.pop("boxes"), **kw})
    image2d = image.detach().float()
    H, W = image2d.shape[-2:]
    sscale = min(H, W) / 256.0

    gen = None
    if seed is not None:
        gen = torch.Generator().manual_seed(seed)
    if torch.is_tensor(init):
        s = init.float()
    elif init == "grid":
        s = seeds_grid(H, W, scales=scales or (0.09, 0.14, 0.20, 0.28))
    elif init == "shotgun":
        s = seeds_shotgun(H, W, n=n_boxes, generator=gen)
    else:
        raise ValueError(f"unknown init mode: {init!r}")
    s = s.to(image2d.device)
    if trace is not None:
        trace.append({"stage": "seeds", "boxes": s.cpu().tolist()})

    with torch.no_grad():
        coarse = _score(image2d, scorer, s[:, 0], s[:, 1], s[:, 2],
                        s[:, 3], 1.2 * sscale, out, context, stretch)
    s = _nms(s, coarse, keep=max(refine_k, topk))
    if trace is not None:
        trace.append({"stage": "nms", "boxes": s.cpu().tolist()})

    cx = s[:, 0].clone().requires_grad_(True)
    cy = s[:, 1].clone().requires_grad_(True)
    w = s[:, 2].clone().requires_grad_(True)
    h = s[:, 3].clone().requires_grad_(True)
    opt = torch.optim.Adam([cx, cy, w, h], lr=2.0 * sscale)

    max_size = 0.9 * max(H, W)
    gstep = 0
    for sigma, steps in schedule:
        sig = sigma * sscale
        for g in opt.param_groups:
            g["lr"] = max(0.35, sig * 0.55)
        for _ in range(steps):
            opt.zero_grad()
            loss = -_score(image2d, scorer, cx, cy, w, h, sig, out, context, stretch).sum()
            loss.backward()
            opt.step()
            with torch.no_grad():
                cx.clamp_(4, W - 4)
                cy.clamp_(4, H - 4)
                w.clamp_(min_size, max_size)
                h.clamp_(min_size, max_size)
            if trace is not None and gstep % trace_every == 0:
                snap("refine", sigma=float(sig), step=gstep)
            gstep += 1

    with torch.no_grad():
        final = _score(image2d, scorer, cx, cy, w, h,
                       schedule[-1][0] * sscale, out, context, stretch)
        boxes = torch.stack([cx, cy, w, h], dim=1)
        boxes = _nms(boxes, final, keep=topk)
        rescored = _score(image2d, scorer, boxes[:, 0], boxes[:, 1],
                          boxes[:, 2], boxes[:, 3],
                          schedule[-1][0] * sscale, out, context, stretch)
    results = []
    for i in range(boxes.shape[0]):
        bcx, bcy, bw, bh = (float(v) for v in boxes[i])
        results.append(BoxResult(
            box=(bcx - bw / 2, bcy - bh / 2, bcx + bw / 2, bcy + bh / 2),
            score=float(rescored[i])))
    results.sort(key=lambda r: -r.score)
    return results
