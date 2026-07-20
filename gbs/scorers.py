"""Training-free differentiable scorers, plus a classifier wrapper.

A scorer maps letterboxed crops (B, 1, out, out) -> (B,) scores and
must be differentiable in the crop. The crop sees only the box
interior (the letterbox mask zeroes everything else), so tightness has
to come from *interior* structure: `blob` rewards content mass in the
center relative to the border ring, which pushes boxes to expand until
their edges reach background — tight boxes around connected content.
"""

from __future__ import annotations

from typing import Callable

import torch


def blob(polarity: str = "bright", context: float = 0.3,
         stretch: bool = True) -> Callable:
    """Score = mean(inside the box) - mean(surround band).

    Pair with `search(..., context=C, stretch=True)` using the SAME
    context and stretch values: the crop then shows the box in its
    central 1/(1+context) region with a surround band around it, so
    growing past the content edge is penalized and shrinking inside it
    forfeits surround contrast — tight boxes are the optimum. The
    stretch crop is what makes the split exact per-axis for non-square
    boxes; with the letterboxed crop (stretch=False) the square split
    rewards collapsing a box's long axis.

    polarity "bright": bright-on-dark content; "dark": dark-on-bright
    (scanned ink on white pages) — the crop is inverted first.
    """
    def scorer(crops: torch.Tensor) -> torch.Tensor:
        x = crops.mean(1)
        if polarity == "dark":
            x = 1.0 - x
        out = x.shape[-1]
        content = out if stretch else out * (1.0 - 2.0 * 0.10)
        half_in = content / (1.0 + context) / 2.0
        c = out / 2.0
        lo, hi = int(round(c - half_in)), int(round(c + half_in))
        pad = 0 if stretch else int(round((out - content) / 2.0))
        inside = x[:, lo:hi, lo:hi]
        band = x[:, pad:out - pad, pad:out - pad] if pad else x
        n_band = band.shape[1] * band.shape[2]
        n_in = inside.shape[1] * inside.shape[2]
        surround = (band.sum((1, 2)) - inside.sum((1, 2))) / \
            max(1, n_band - n_in)
        return inside.mean((1, 2)) - surround
    return scorer


def template(patch: torch.Tensor) -> Callable:
    """Normalized cross-correlation against a reference crop.

    patch: (out, out), (1, out, out) or (3, out, out) float in [0, 1].
    An RGB patch matches in color — decisive for small objects whose
    strongest cue is hue (a red-handled curling rock on white ice).
    """
    t = patch.detach().float()
    if t.dim() == 2:
        t = t[None]
    C = t.shape[0]
    t = t - t.mean()
    t = t / (t.norm() + 1e-8)

    def scorer(crops: torch.Tensor) -> torch.Tensor:
        x = crops if C > 1 else crops.mean(1, keepdim=True)
        x = x - x.mean((1, 2, 3), keepdim=True)
        x = x / (x.flatten(1).norm(dim=1)[:, None, None, None] + 1e-8)
        return (x * t.to(x.device)).sum((1, 2, 3))
    return scorer


def wrap_classifier(model: torch.nn.Module | Callable,
                    class_idx: int) -> Callable:
    """Adapt any frozen classifier over (B, 1, out, out) crops: the
    score is the target class's log-softmax logit."""
    def scorer(crops: torch.Tensor) -> torch.Tensor:
        logits = model(crops)
        return torch.log_softmax(logits, dim=1)[:, class_idx]
    return scorer
