# gaussian-bbox-search

Differentiable bounding-box search: represent the image as a field of
per-pixel Gaussians, crop through a box differentiably, score the crop
with a frozen differentiable scorer, and **gradient-ascend the box
corners** while annealing sigma coarse-to-fine. Generalized from the
proven reference solution in `reference/` (9/10 calibration pass rate,
oracle 10/10; see the artifact bundle).

```python
import torch
from gbs import search, scorers

img = ...  # (H, W) float tensor in [0, 1]

# tiled grid mode: exhaustive position x scale x aspect seeding
best = search(img, scorers.blob("dark"), init="grid", context=0.3)

# random shotgun mode: constant seed budget at any image size
best = search(img, scorers.blob("dark"), init="shotgun",
              n_boxes=512, context=0.3, seed=7)

x1, y1, x2, y2 = best[0].box            # pixels
nx1, ny1, nx2, ny2 = best[0].normalized(img.shape[1], img.shape[0])
```

## Seeding modes

- **`init="grid"`** — deterministic tiling over position × scale ×
  aspect, coarse-scored, NMS'd to `refine_k` survivors. Never misses;
  cost grows with image area.
- **`init="shotgun"`** — `n_boxes` random boxes: uniform position,
  log-uniform scale, log-uniform aspect. Constant budget on any image
  size; seedable.

Both feed the same anneal-refine loop (`DEFAULT_SCHEDULE`, sigma scaled
by `min(H, W)/256`).

## Video: a range of frames in parallel

```python
from gbs import search_video

# frames: (T, H, W) tensor or list of same-size (H, W) tensors
per_frame = search_video(frames, scorers.blob("dark"), init="shotgun",
                         n_boxes=256, context=0.3, stretch=True, topk=3)
per_frame[t][0].box     # best box in frame t
```

Box parameters are independent across frames, so one Adam over the
concatenated (frame, box) population advances every frame per step —
per-frame parallelism on CPU or GPU, batched through a frame-indexed
crop (`gaussian_crop_frames`). Shotgun draws fresh seeds per frame;
grid tiles each frame identically.

## Scorers

A scorer maps letterboxed crops `(B, 1, out, out) → (B,)` scores,
differentiably. Built-ins (`gbs.scorers`):

- `blob(polarity, context)` — training-free: mean(inside) −
  mean(surround band). Finds bright-on-dark or dark-on-bright (`"dark"`,
  for scanned ink) content. **Pass the same `context`, plus
  `stretch=True`, to `search()`** — the surround band is what gives an
  undersized box a gradient to grow, and the stretch crop is what keeps
  the inside/band split exact for non-square boxes (letterboxed, the
  square split rewards collapsing a box's long axis — measured).
- `template(patch)` — normalized cross-correlation against an exemplar
  crop.
- `wrap_classifier(model, class_idx)` — any frozen classifier's
  log-softmax logit (the reference task's recognizer, CLIP heads, ...).

## Layout

- `gbs/` — the library (`crop.py`, `search.py`, `scorers.py`). Torch +
  numpy only, CPU-fine.
- `reference/` — the original 256×256 letter-scene solution and task
  instruction, for provenance. The full calibration artifact bundle
  (runs, QA, agent logs) lives outside this repo in
  `../gaussian-bbox-search-bundle/`.
- `tests/` — planted-rectangle recovery in both modes
  (`PYTHONPATH=. python tests/test_search.py`).

## Downstream

Consumed by blindsight-harness plugins (`$HARNESS_PLUGINS`) in
long-detour (figure localization on scanned pages) and FrostPath
(broadcast/ice object search): the backend wraps `search()` behind the
harness `locate`/`propose_regions` verbs.
