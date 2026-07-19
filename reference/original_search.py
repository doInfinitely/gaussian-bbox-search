"""Reference differentiable Gaussian bbox search (oracle prototype)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

IMG = 256
OUT = 32
MARGIN = 0.10
INNER = OUT * (1.0 - 2.0 * MARGIN)
WMIN, WMAX = 6.0, 130.0


def _gaussian_crop(image2d, x1, y1, x2, y2, sigma):
    """Aspect-preserving letterboxed differentiable crop of a batch of boxes.

    image2d: (H, W). x1,y1,x2,y2: (B,) box corners. Returns (B, 1, OUT, OUT)."""
    H, W = image2d.shape
    w = (x2 - x1).clamp(min=1.0)
    h = (y2 - y1).clamp(min=1.0)
    long = torch.maximum(w, h)
    scale = INNER / long                      # output px per source px
    content_w = w * scale                     # (B,)
    content_h = h * scale
    x_off = (OUT - content_w) * 0.5
    y_off = (OUT - content_h) * 0.5

    j = torch.arange(OUT, dtype=torch.float32) + 0.5      # (OUT,)
    # source coords, linear & separable
    src_x = x1[:, None] + (j[None, :] - x_off[:, None]) / scale[:, None]   # (B,OUT)
    src_y = y1[:, None] + (j[None, :] - y_off[:, None]) / scale[:, None]   # (B,OUT)

    ax = torch.arange(W, dtype=torch.float32)
    ay = torch.arange(H, dtype=torch.float32)
    two_s2 = 2.0 * sigma * sigma
    Wx = torch.exp(-((src_x[:, :, None] - ax[None, None, :]) ** 2) / two_s2)  # (B,OUT,W)
    Wy = torch.exp(-((src_y[:, :, None] - ay[None, None, :]) ** 2) / two_s2)  # (B,OUT,H)
    Wx = Wx / (Wx.sum(-1, keepdim=True) + 1e-8)
    Wy = Wy / (Wy.sum(-1, keepdim=True) + 1e-8)

    # crop = Wy @ image @ Wx^T
    m1 = torch.matmul(Wy, image2d)                        # (B,OUT,W)
    crop = torch.matmul(m1, Wx.transpose(1, 2))           # (B,OUT,OUT)

    # soft letterbox mask (padding -> 0), differentiable in content_w/h
    k = 2.0
    mx = torch.sigmoid(k * (j[None, :] - x_off[:, None])) * \
        torch.sigmoid(k * (x_off[:, None] + content_w[:, None] - j[None, :]))
    my = torch.sigmoid(k * (j[None, :] - y_off[:, None])) * \
        torch.sigmoid(k * (y_off[:, None] + content_h[:, None] - j[None, :]))
    mask = my[:, :, None] * mx[:, None, :]                # (B,OUT,OUT)
    crop = crop * mask
    return crop.unsqueeze(1)


def _score(image2d, rec, cx, cy, w, h, sigma, target_class):
    x1 = cx - w / 2; y1 = cy - h / 2; x2 = cx + w / 2; y2 = cy + h / 2
    crop = _gaussian_crop(image2d, x1, y1, x2, y2, sigma)
    logits = rec(crop.reshape(-1, 1, OUT, OUT))
    return F.log_softmax(logits, dim=1)[:, target_class]


def detect(image: torch.Tensor, target_class: int, recognizer_path: str):
    torch.manual_seed(1234)
    rec = torch.jit.load(recognizer_path)
    rec.eval()
    for p in rec.parameters():
        p.requires_grad_(False)
    image2d = image[0].detach()

    # ---- Stage 1: dense coarse grid scan (exhaustive shotgun over position x
    # scale) so the target region is never missed, unlike a sparse init that can
    # land entirely in background. ----
    scales = [24.0, 36.0, 52.0, 72.0]
    # aspect variants (w_factor, h_factor) so thin (I, J) and wide (W, M) letters
    # are seeded, not just square glyphs.
    aspects = [(1.0, 1.0), (0.4, 1.0), (1.0, 0.4)]
    coords = np.arange(16, IMG - 15, 13, dtype=np.float32)
    gx, gy = np.meshgrid(coords, coords)
    gx = gx.ravel(); gy = gy.ravel()
    cxs = []; cys = []; ws = []; hs = []
    for s in scales:
        for (wf, hf) in aspects:
            cxs.append(gx); cys.append(gy)
            ws.append(np.full_like(gx, s * wf)); hs.append(np.full_like(gx, s * hf))
    cx0 = torch.tensor(np.concatenate(cxs))
    cy0 = torch.tensor(np.concatenate(cys))
    w0 = torch.tensor(np.concatenate(ws))
    h0 = torch.tensor(np.concatenate(hs))
    with torch.no_grad():
        scan = _score(image2d, rec, cx0, cy0, w0, h0, 1.2, target_class)

    # ---- NMS: keep the top few well-separated seeds ----
    order = torch.argsort(scan, descending=True)
    seeds = []
    for idx in order.tolist():
        px, py = float(cx0[idx]), float(cy0[idx])
        pw, ph = float(w0[idx]), float(h0[idx])
        if all((px - sx) ** 2 + (py - sy) ** 2 > (0.5 * min(max(sw, sh), max(pw, ph))) ** 2
               for sx, sy, sw, sh in seeds):
            seeds.append((px, py, pw, ph))
        if len(seeds) >= 12:
            break

    init = torch.tensor([[s[0], s[1], s[2], s[3]] for s in seeds], dtype=torch.float32)
    cx = init[:, 0].clone().requires_grad_(True)
    cy = init[:, 1].clone().requires_grad_(True)
    w = init[:, 2].clone().requires_grad_(True)
    h = init[:, 3].clone().requires_grad_(True)
    opt = torch.optim.Adam([cx, cy, w, h], lr=2.0)

    # ---- Stage 2: differentiable gradient-ascent refinement with sigma
    # annealing (coarse-to-fine) -- essential for tight, sub-pixel IoU. ----
    schedule = [(4.0, 50), (2.5, 50), (1.5, 60), (0.9, 60), (0.6, 50), (0.4, 50), (0.3, 40)]
    for sigma, steps in schedule:
        for g in opt.param_groups:
            g["lr"] = max(0.35, sigma * 0.55)
        for _ in range(steps):
            opt.zero_grad()
            loss = -(_score(image2d, rec, cx, cy, w, h, sigma, target_class).sum())
            loss.backward()
            opt.step()
            with torch.no_grad():
                cx.clamp_(4, IMG - 4); cy.clamp_(4, IMG - 4)
                w.clamp_(WMIN, WMAX); h.clamp_(WMIN, WMAX)

    with torch.no_grad():
        final = _score(image2d, rec, cx, cy, w, h, 0.35, target_class)
        best = int(final.argmax())
        bx1 = float(cx[best] - w[best] / 2); by1 = float(cy[best] - h[best] / 2)
        bx2 = float(cx[best] + w[best] / 2); by2 = float(cy[best] + h[best] / 2)
    return (bx1, by1, bx2, by2)
