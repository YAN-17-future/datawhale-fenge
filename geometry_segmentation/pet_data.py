"""Load official Oxford-IIIT Pet splits and map trimaps to binary labels."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def decode_trimap(trimap):
    """Return foreground and valid pixels; original labels are 1, 2, 3."""
    labels = np.asarray(trimap)
    if not np.isin(labels, [1, 2, 3]).all():
        raise ValueError("Oxford Pet trimaps must contain only labels 1, 2 and 3")
    return (labels == 1), (labels != 3)


class PetDataset(Dataset):
    def __init__(self, root, split, count, seed, size=96):
        if split not in ("trainval", "test"):
            raise ValueError("split must be trainval or test")
        self.root = Path(root)
        lines = (self.root / "annotations" / f"{split}.txt").read_text().splitlines()
        ids = [line.split()[0] for line in lines if line.strip()]
        if count < 1 or count > len(ids):
            raise ValueError(f"count must be between 1 and {len(ids)}")
        indexes = np.random.default_rng(seed).permutation(len(ids))[:count]
        self.ids = [ids[index] for index in indexes]
        self.size = size

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        name = self.ids[index]
        with Image.open(self.root / "images" / f"{name}.jpg") as original:
            original_size = original.size
            image = original.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
            rgb = np.asarray(image, dtype=np.float32) / 255.0
        with Image.open(self.root / "annotations" / "trimaps" / f"{name}.png") as original_mask:
            if original_mask.size != original_size:
                raise ValueError(f"Image and trimap sizes differ for {name}")
            mask = original_mask.resize((self.size, self.size), Image.Resampling.NEAREST)
            target, valid = decode_trimap(mask)
        if not valid.any():
            raise ValueError(f"No evaluable pixels remain in {name} after resizing")
        return (torch.from_numpy(rgb.transpose(2, 0, 1).copy()),
                torch.from_numpy(target[None].copy()).float(),
                torch.from_numpy(valid[None].copy()), name)
