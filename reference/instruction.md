# Differentiable Bounding-Box Search via Gaussian Image Rendering

Implement a differentiable object-detection pipeline that finds a target character in a
256x256 scene image by optimizing bounding-box coordinates with gradient ascent through a
frozen character recognizer. **CPU-only — no GPU is available.**

## What you build

Two functions, in the files under `/workspace/solution/`:

```python
# solution/recognizer.py
def train_recognizer(font_dir: str, save_path: str) -> None: ...

# solution/search.py
def detect(image: torch.Tensor, target_class: int, recognizer_path: str
           ) -> tuple[float, float, float, float]: ...
```

### 1. `train_recognizer(font_dir, save_path)`
Train a small CNN character recognizer on glyphs rendered from the fonts in `font_dir`.
- Input: 32x32 grayscale, float32 in `[0, 1]`, shape `(N, 1, 32, 32)`. Output: 26-class
  logits, shape `(N, 26)` (A=0, B=1, ..., Z=25).
- Save the model to `save_path` as a **TorchScript** module:
  `torch.jit.save(torch.jit.script(model), save_path)`. It must be loadable with
  `torch.jit.load(save_path)` and callable on a `(N, 1, 32, 32)` float32 tensor.

### 2. `detect(image, target_class, recognizer_path)`
Find the single instance of `target_class` in `image` (shape `(1, 256, 256)`, float32
`[0, 1]`, white glyphs on a black background) and return its bounding box
`(x1, y1, x2, y2)` in pixel coordinates.

Suggested algorithm (the intended method):
- Represent the image as a set of 2D Gaussians, one per pixel, each centered at its pixel
  center with standard deviation sigma — a continuous, differentiable image field.
- Learnable parameters: the box corners `(x1, y1, x2, y2)`.
- Compute the "view" through the box: evaluate the Gaussian image field at query points
  determined by the box coordinates to produce a cropped image. **Letterbox** (aspect-
  preserving scale + pad) the crop to 32x32. All spatial ops must be differentiable.
- Run the frozen recognizer on the crop, take the target-class logit, and use gradient
  **ascent** on `(x1, y1, x2, y2)` to maximize it.
- **Anneal sigma** from large (blurry — smooth, global landscape) to small (sharp —
  precise localization) to avoid local minima.
- **Shotgun initialization:** start many boxes across the image, optimize in parallel, and
  return the one with the highest target-class confidence.

## How it is graded (both gates must pass)

- **Gate 1 — recognizer accuracy.** Your saved recognizer is evaluated on 260 glyphs
  (10 per class) rendered in a **held-out font you are not given**, at 32x32. It must reach
  **>= 85% top-1 accuracy**.
- **Gate 2 — detection IoU.** `detect()` is run on 10 freshly generated 256x256 scenes
  (seed derived from a hash of your source, so you cannot precompute). Each scene has 4-7
  non-overlapping letters at random positions and sizes; exactly one is the target. The
  mean IoU between your predicted box and the ground-truth box must be **>= 0.7**.

Each `detect()` call has a **per-scene wall-clock limit of 180 seconds** (CPU); a brute-force
multi-scale sliding-window scan will not fit, but the intended gradient search runs in a few
seconds. Grading is reward = 1 only if both gates pass.

## Conventions & environment

- Coordinates: origin top-left. `(x1, y1)` = top-left corner, `(x2, y2)` = bottom-right.
- `/workspace/fonts/` — 5 TrueType training fonts.
- `/workspace/glyph_renderer.py` — read-only. `render_glyph(char, font_path, size=32) ->
  (1, size, size)` float32 tensor of a rendered character.
- `/workspace/scene_generator.py` — read-only. `generate_scene(seed, font_dir) -> dict`
  with keys `image`, `glyphs`, `target_class`, `target_bbox`. Use it to build practice
  scenes; the grader uses seeds you cannot predict.
- CPU-only. Available libraries: PyTorch (CPU build), torchvision, Pillow, numpy. No internet.
- Edit only the files under `/workspace/solution/`.
