from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

CLASSES: tuple[str, ...] = ("OK", "SCRATCH", "STAIN", "DENT")
IMAGE_SIZE = 64


def generate_tile(label_idx: int, rng: np.random.Generator) -> np.ndarray:
    """Render a synthetic 64x64 industrial brushed-metal inspection tile for one of 4 defect classes."""
    # Brushed metal background with horizontal grain & subtle lighting gradient
    grad = np.linspace(0.72, 0.84, IMAGE_SIZE, dtype=np.float32)[:, None]
    grain = rng.normal(0.0, 0.025, size=(IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)
    base = np.clip(grad + grain, 0.0, 1.0)
    rgb = np.stack([base * 0.96, base * 0.98, base * 1.0], axis=-1)
    img = Image.fromarray((rgb * 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    cls = CLASSES[label_idx]
    if cls == "SCRATCH":
        # Thin high-contrast linear scratch
        x0 = int(rng.integers(6, 22))
        y0 = int(rng.integers(8, IMAGE_SIZE - 8))
        x1 = int(rng.integers(42, IMAGE_SIZE - 6))
        y1 = int(rng.integers(8, IMAGE_SIZE - 8))
        width = int(rng.integers(1, 3))
        draw.line([(x0, y0), (x1, y1)], fill=(35, 35, 42), width=width)
        draw.line([(x0, min(IMAGE_SIZE - 1, y0 + 1)), (x1, min(IMAGE_SIZE - 1, y1 + 1))], fill=(245, 245, 250), width=1)
    elif cls == "STAIN":
        # Irregular dark amber/oil stain blob
        cx = int(rng.integers(16, IMAGE_SIZE - 16))
        cy = int(rng.integers(16, IMAGE_SIZE - 16))
        rx = int(rng.integers(8, 16))
        ry = int(rng.integers(7, 15))
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(115, 78, 38))
        draw.ellipse([cx - rx // 2, cy - ry // 2, cx + rx // 2, cy + ry // 2], fill=(82, 52, 24))
    elif cls == "DENT":
        # Circular indentation with shadow on one rim and specular highlight on opposite rim
        cx = int(rng.integers(18, IMAGE_SIZE - 18))
        cy = int(rng.integers(18, IMAGE_SIZE - 18))
        r = int(rng.integers(7, 13))
        draw.ellipse([cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2], fill=(75, 80, 92))
        draw.ellipse([cx - r + 2, cy - r + 2, cx + r + 2, cy + r + 2], fill=(238, 240, 246))
        draw.ellipse([cx - r + 1, cy - r + 1, cx + r - 1, cy + r - 1], fill=(140, 146, 158))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    # Add light camera sensor noise
    arr = np.clip(arr + rng.normal(0.0, 0.015, size=arr.shape).astype(np.float32), 0.0, 1.0)
    return arr


def generate_dataset(samples_per_class: int = 240, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Return NCHW float32 tensor X of shape (N, 3, 64, 64) and int64 labels y."""
    rng = np.random.default_rng(seed)
    images = []
    labels = []
    for cls_idx in range(len(CLASSES)):
        for _ in range(samples_per_class):
            hwc = generate_tile(cls_idx, rng)
            images.append(np.transpose(hwc, (2, 0, 1)))
            labels.append(cls_idx)
    X = np.stack(images, axis=0).astype(np.float32)
    y = np.array(labels, dtype=np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def preprocess_pil_image(image: Image.Image) -> np.ndarray:
    """Convert any PIL image into (1, 3, 64, 64) float32 NCHW array."""
    rgb = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))[None, :, :, :]
