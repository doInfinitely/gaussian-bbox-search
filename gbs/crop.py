"""Differentiable Gaussian crop.

The image is treated as a field of per-pixel Gaussians, so a crop
evaluated at box-determined query points is differentiable in the box
corners. Aspect-preserving letterbox to a square output, with a soft
(sigmoid) padding mask so the letterbox edges are differentiable too.

Generalized from the 256x256 reference solution (reference/
original_search.py): arbitrary image size, output size, device, and a
memory-bounded chunked path for large batches x large images.
"""

from __future__ import annotations

import torch

MARGIN = 0.10


def gaussian_crop(image2d: torch.Tensor, x1: torch.Tensor,
                  y1: torch.Tensor, x2: torch.Tensor, y2: torch.Tensor,
                  sigma: float, out: int = 32, context: float = 0.0,
                  chunk: int = 256) -> torch.Tensor:
    """Crop a batch of boxes from one image, differentiably.

    image2d: (H, W) float. x1,y1,x2,y2: (B,) box corners in pixels.
    Returns (B, 1, out, out). Separable: cost is O(B*out*(H+W)).

    context > 0 widens the sampled region by that fraction around the
    box center (e.g. 0.3 -> a 30% surround band), letting a scorer see
    what lies just OUTSIDE the box — without it, an undersized box
    inside uniform content has zero gradient to grow.
    """
    if x1.shape[0] > chunk:
        return torch.cat([
            gaussian_crop(image2d, x1[i:i + chunk], y1[i:i + chunk],
                          x2[i:i + chunk], y2[i:i + chunk], sigma, out,
                          context)
            for i in range(0, x1.shape[0], chunk)])
    if context > 0.0:
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        wh = (x2 - x1) * (0.5 * (1.0 + context))
        hh = (y2 - y1) * (0.5 * (1.0 + context))
        x1, x2 = cx - wh, cx + wh
        y1, y2 = cy - hh, cy + hh
    H, W = image2d.shape
    dev = image2d.device
    inner = out * (1.0 - 2.0 * MARGIN)
    w = (x2 - x1).clamp(min=1.0)
    h = (y2 - y1).clamp(min=1.0)
    long = torch.maximum(w, h)
    scale = inner / long                       # output px per source px
    content_w = w * scale
    content_h = h * scale
    x_off = (out - content_w) * 0.5
    y_off = (out - content_h) * 0.5

    j = torch.arange(out, dtype=torch.float32, device=dev) + 0.5
    src_x = x1[:, None] + (j[None, :] - x_off[:, None]) / scale[:, None]
    src_y = y1[:, None] + (j[None, :] - y_off[:, None]) / scale[:, None]

    ax = torch.arange(W, dtype=torch.float32, device=dev)
    ay = torch.arange(H, dtype=torch.float32, device=dev)
    two_s2 = 2.0 * sigma * sigma
    Wx = torch.exp(-((src_x[:, :, None] - ax[None, None, :]) ** 2) / two_s2)
    Wy = torch.exp(-((src_y[:, :, None] - ay[None, None, :]) ** 2) / two_s2)
    Wx = Wx / (Wx.sum(-1, keepdim=True) + 1e-8)
    Wy = Wy / (Wy.sum(-1, keepdim=True) + 1e-8)

    m1 = torch.matmul(Wy, image2d)             # (B, out, W)
    crop = torch.matmul(m1, Wx.transpose(1, 2))

    k = 2.0                                    # soft letterbox mask
    mx = torch.sigmoid(k * (j[None, :] - x_off[:, None])) * \
        torch.sigmoid(k * (x_off[:, None] + content_w[:, None] - j[None, :]))
    my = torch.sigmoid(k * (j[None, :] - y_off[:, None])) * \
        torch.sigmoid(k * (y_off[:, None] + content_h[:, None] - j[None, :]))
    crop = crop * (my[:, :, None] * mx[:, None, :])
    return crop.unsqueeze(1)
