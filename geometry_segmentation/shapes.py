"""Generate RGB images and aligned binary foreground masks in memory."""

import numpy as np
import torch
from torch.utils.data import Dataset


def generate_sample(rng, size=64, *, contrast=0.65):
    """Return float32 arrays with shapes [3, H, W] and [1, H, W]."""
    if size < 16:
        raise ValueError("size must be at least 16")

    rows, columns = np.ogrid[:size, :size]
    radius = rng.integers(size // 9, size // 5 + 1)
    center_row, center_column = rng.integers(radius, size - radius, size=2)
    circle = (rows - center_row) ** 2 + (columns - center_column) ** 2 <= radius**2

    height, width = rng.integers(size // 4, size // 2, size=2)
    top = rng.integers(0, size - height + 1)
    left = rng.integers(0, size - width + 1)
    rectangle = (
        (top <= rows) & (rows < top + height)
        & (left <= columns) & (columns < left + width)
    )

    background = rng.uniform(0.07, 0.17, size=3)
    image = np.broadcast_to(background, (size, size, 3)).copy()
    image[circle] = background + contrast * rng.uniform(0.5, 1.0, size=3)
    image[rectangle] = background + contrast * rng.uniform(0.5, 1.0, size=3)
    image += rng.normal(0, 0.025, size=image.shape)
    image = np.clip(image, 0, 1).astype(np.float32).transpose(2, 0, 1).copy()

    # Overlap remains foreground even though the rectangle is drawn last.
    mask = (circle | rectangle)[None].astype(np.float32)
    return image, mask


class ShapesDataset(Dataset):
    """Generate a split from its own random number generator."""

    def __init__(self, count, seed, size=64, *, contrast=0.65):
        rng = np.random.default_rng(seed)
        self.samples = []
        for _ in range(count):
            image, mask = generate_sample(rng, size, contrast=contrast)
            self.samples.append((torch.from_numpy(image), torch.from_numpy(mask)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]
