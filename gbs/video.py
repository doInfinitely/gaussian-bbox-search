"""Batched multi-frame search: every frame's candidate boxes optimize
jointly in one vectorized anneal-refine loop.

Box parameters are independent across frames, so a single Adam over
the concatenated (frame, box) population IS per-frame parallelism —
one optimizer step advances every frame at once, on CPU or GPU. Wall-
clock for T frames is far below T sequential searches because the
per-step cost is matmul-batched.
"""

from __future__ import annotations

from typing import Sequence

import torch

from .crop import gaussian_crop_frames
from .search import (BoxResult, DEFAULT_SCHEDULE, Scorer, _nms,
                     seeds_grid, seeds_shotgun)


def _score_frames(frames, fidx, scorer, cx, cy, w, h, sigma, out,
                  context, stretch):
    x1 = cx - w / 2
    y1 = cy - h / 2
    crop = gaussian_crop_frames(frames, fidx, x1, y1, x1 + w, y1 + h,
                                sigma, out, context, stretch)
    return scorer(crop)


def search_video(frames: torch.Tensor | Sequence[torch.Tensor],
                 scorer: Scorer, *, init: str = "shotgun",
                 n_boxes: int = 256, refine_k: int = 8, out: int = 32,
                 schedule: Sequence[tuple[float, int]] = DEFAULT_SCHEDULE,
                 min_size: float = 4.0, topk: int = 1,
                 context: float = 0.0, stretch: bool = False,
                 seed: int | None = 1234) -> list[list[BoxResult]]:
    """Search a set/range of frames in parallel.

    frames: (T, H, W) tensor, or a sequence of (H, W)/(1, H, W)
    tensors of equal size, float in [0, 1].
    Returns one list of `topk` BoxResults per frame, best first.

    Same knobs as `search()`; "shotgun" draws `n_boxes` fresh seeds
    per frame, "grid" tiles each frame identically.
    """
    if not torch.is_tensor(frames):
        frames = torch.stack([f[0] if f.dim() == 3 else f
                              for f in frames])
    frames = frames.detach().float()
    T, H, W = frames.shape
    sscale = min(H, W) / 256.0

    gen = None
    if seed is not None:
        gen = torch.Generator().manual_seed(seed)
    per_frame = []
    for t in range(T):
        if init == "grid":
            s = seeds_grid(H, W)
        elif init == "shotgun":
            s = seeds_shotgun(H, W, n=n_boxes, generator=gen)
        else:
            raise ValueError(f"unknown init mode: {init!r}")
        per_frame.append(s)
    seeds = torch.cat(per_frame).to(frames.device)
    fidx = torch.repeat_interleave(
        torch.arange(T, device=frames.device),
        torch.tensor([len(s) for s in per_frame],
                     device=frames.device))

    with torch.no_grad():
        coarse = _score_frames(frames, fidx, scorer, seeds[:, 0],
                               seeds[:, 1], seeds[:, 2], seeds[:, 3],
                               1.2 * sscale, out, context, stretch)
    kept, kept_idx = [], []
    keep = max(refine_k, topk)
    for t in range(T):
        m = fidx == t
        k = _nms(seeds[m], coarse[m], keep=keep)
        kept.append(k)
        kept_idx.append(torch.full((k.shape[0],), t,
                                   device=frames.device))
    s = torch.cat(kept)
    fidx = torch.cat(kept_idx)

    cx = s[:, 0].clone().requires_grad_(True)
    cy = s[:, 1].clone().requires_grad_(True)
    w = s[:, 2].clone().requires_grad_(True)
    h = s[:, 3].clone().requires_grad_(True)
    opt = torch.optim.Adam([cx, cy, w, h], lr=2.0 * sscale)

    max_size = 0.9 * max(H, W)
    for sigma, steps in schedule:
        sig = sigma * sscale
        for g in opt.param_groups:
            g["lr"] = max(0.35, sig * 0.55)
        for _ in range(steps):
            opt.zero_grad()
            loss = -_score_frames(frames, fidx, scorer, cx, cy, w, h,
                                  sig, out, context, stretch).sum()
            loss.backward()
            opt.step()
            with torch.no_grad():
                cx.clamp_(4, W - 4)
                cy.clamp_(4, H - 4)
                w.clamp_(min_size, max_size)
                h.clamp_(min_size, max_size)

    results: list[list[BoxResult]] = []
    with torch.no_grad():
        final = _score_frames(frames, fidx, scorer, cx, cy, w, h,
                              schedule[-1][0] * sscale, out, context, stretch)
        boxes = torch.stack([cx, cy, w, h], dim=1)
        for t in range(T):
            m = fidx == t
            b = _nms(boxes[m], final[m], keep=topk)
            sc = _score_frames(frames,
                               torch.full((b.shape[0],), t,
                                          device=frames.device),
                               scorer, b[:, 0], b[:, 1], b[:, 2],
                               b[:, 3], schedule[-1][0] * sscale, out,
                               context, stretch)
            rs = []
            for i in range(b.shape[0]):
                bcx, bcy, bw, bh = (float(v) for v in b[i])
                rs.append(BoxResult(
                    box=(bcx - bw / 2, bcy - bh / 2,
                         bcx + bw / 2, bcy + bh / 2),
                    score=float(sc[i])))
            rs.sort(key=lambda r: -r.score)
            results.append(rs)
    return results
