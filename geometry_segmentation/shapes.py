"""Generate RGB images and aligned binary foreground masks in memory."""

import numpy as np
import torch
from torch.utils.data import Dataset


def _circle(rng, size, rows, columns, *, tiny=False):
    radius = size // 16 if tiny else rng.integers(size // 9, size // 5 + 1)
    center_row, center_column = rng.integers(radius, size - radius, size=2)
    return (rows - center_row) ** 2 + (columns - center_column) ** 2 <= radius**2


def _rectangle(rng, size, rows, columns):
    height, width = rng.integers(size // 4, size // 2, size=2)
    top = rng.integers(0, size - height + 1)
    left = rng.integers(0, size - width + 1)
    return (
        (top <= rows) & (rows < top + height)
        & (left <= columns) & (columns < left + width)
    )


def generate_sample(rng, size=64, *, contrast=0.65, scene="pair"):
    """Return float32 RGB [3,H,W] and the union of all shapes [1,H,W]."""
    if size < 16:
        raise ValueError("size must be at least 16")

    # A column of row indices and a row of column indices broadcast to [H, W].
    coordinates = np.arange(size)
    rows = coordinates[:, None]
    columns = coordinates[None, :]
    # Sample geometry before colors to preserve the original seeded pairs.
    if scene == "pair":
        shapes = [_circle(rng, size, rows, columns), _rectangle(rng, size, rows, columns)]
    elif scene == "rectangle":
        shapes = [_rectangle(rng, size, rows, columns)]
    elif scene in ("circle", "tiny_circle"):
        shapes = [_circle(rng, size, rows, columns, tiny=scene == "tiny_circle")]
    elif scene == "three_circles":
        shapes = [_circle(rng, size, rows, columns) for _ in range(3)]
    else:
        raise ValueError(f"Unknown scene: {scene}")

    background = rng.uniform(0.07, 0.17, size=3)
    image = np.broadcast_to(background, (size, size, 3)).copy()
    mask = np.zeros((size, size), dtype=bool)
    for shape in shapes:
        image[shape] = background + contrast * rng.uniform(0.5, 1.0, size=3)
        mask |= shape
    image += rng.normal(0, 0.025, size=image.shape)
    image = np.clip(image, 0, 1).astype(np.float32).transpose(2, 0, 1).copy()
    return image, mask[None].astype(np.float32)


class ShapesDataset(Dataset):
    """Generate a split from its own random number generator."""

    def __init__(self, count, seed, size=64, *, contrast=0.65, scene="pair"):
        rng = np.random.default_rng(seed)
        self.samples = []
        for _ in range(count):
            image, mask = generate_sample(rng, size, contrast=contrast, scene=scene)
            self.samples.append((torch.from_numpy(image), torch.from_numpy(mask)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]
