"""Planted-rectangle recovery, both seeding modes, CPU-fast.

A short anneal is enough here because the blob scorer's landscape is
benign; the default schedule is tuned for recognizer landscapes.
"""

import torch

from gbs import search, scorers

SHORT = ((4.0, 30), (2.0, 30), (1.0, 30), (0.5, 30))


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua


def scene(H=192, W=256, box=(150, 60, 210, 120)):
    img = torch.zeros(H, W)
    x1, y1, x2, y2 = box
    img[y1:y2, x1:x2] = 1.0
    img += 0.05 * torch.rand(H, W, generator=torch.Generator().manual_seed(0))
    return img.clamp(0, 1), box


def test_grid_mode():
    img, truth = scene()
    r = search(img, scorers.blob("bright"), init="grid", schedule=SHORT,
               refine_k=8, context=0.3)
    assert iou(r[0].box, truth) >= 0.7, r[0]


def test_shotgun_mode():
    img, truth = scene()
    r = search(img, scorers.blob("bright"), init="shotgun", n_boxes=256,
               schedule=SHORT, refine_k=8, context=0.3, seed=7)
    assert iou(r[0].box, truth) >= 0.7, r[0]


def test_normalized_and_topk():
    img, truth = scene()
    img[130:170, 30:80] = 1.0                    # second, smaller blob
    r = search(img, scorers.blob("bright"), init="grid", schedule=SHORT,
               refine_k=10, topk=2, context=0.3)
    assert len(r) == 2
    n = r[0].normalized(img.shape[1], img.shape[0])
    assert all(0.0 <= v <= 1.0 for v in n)


if __name__ == "__main__":
    for f in (test_grid_mode, test_shotgun_mode, test_normalized_and_topk):
        f()
        print(f.__name__, "ok")
