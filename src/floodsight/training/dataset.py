"""Read and tile comparable train/validation samples from the Phase 1 inventory."""

from dataclasses import dataclass
import hashlib

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from floodsight.data.labels import IGNORE, derive
from floodsight.training.patches import augment


@dataclass(frozen=True)
class Patch:
    chip_id: str
    row: int
    col: int
    image: np.ndarray
    target: np.ndarray


def _read(root, product, bands):
    path = root / product["path"]
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != product["sha256"]:
            raise ValueError(f"raw file changed since inventory: {product['path']}")
    indexes = [product["bands"].index(name) + 1 for name in bands]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(
        path, GEOREF_SOURCES="INTERNAL"
    ) as raster:
        return raster.read(indexes, masked=True)


def load_patches(root, inventory, chip_ids, config):
    indexed = {chip["chip_id"]: chip for chip in inventory["chips"]}
    size = config["patch_size"]
    patches = []
    for chip_id in chip_ids:
        products = indexed[chip_id]["products"]
        radar = _read(root, products["radar"], config["radar_bands"])
        optical = _read(root, products["optical"], config["optical_bands"])
        hand = _read(root, products["water"], ["water"])[0]
        permanent = _read(root, products["permanent"], ["permanent"])[0]

        target = derive(hand, permanent)
        stacked = np.ma.concatenate((radar, optical)).astype(np.float32).filled(np.nan)
        target[~np.isfinite(stacked).all(axis=0)] = IGNORE
        height, width = target.shape
        if height % size or width % size:
            raise ValueError(f"patch size must divide the chip dimensions: {chip_id}")
        for row in range(0, height, size):
            for col in range(0, width, size):
                region = np.s_[row:row + size, col:col + size]
                labels = target[region]
                if (labels != IGNORE).any():
                    patches.append(Patch(chip_id, row, col,
                                         stacked[:, region[0], region[1]], labels))
    if not patches:
        raise ValueError("fold contains no eligible patches")
    return patches


def fit_normalization(patches):
    channels = patches[0].image.shape[0]
    total = np.zeros(channels, dtype=np.float64)
    squares = np.zeros(channels, dtype=np.float64)
    count = 0
    for patch in patches:
        values = patch.image[:, patch.target != IGNORE].astype(np.float64)
        total += values.sum(axis=1)
        squares += (values * values).sum(axis=1)
        count += values.shape[1]
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean**2, 0))
    return mean.astype(np.float32), np.where(std > 0, std, 1).astype(np.float32)


class PatchDataset(Dataset):
    def __init__(self, patches, channels, normalization, seed=None):
        self.patches = patches
        self.channels = channels
        self.mean, self.std = (values[channels, None, None] for values in normalization)
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, index):
        patch = self.patches[index]
        values = (patch.image[self.channels] - self.mean) / self.std
        # Use the same input validity for all modalities without exposing label coverage.
        values[:, ~np.isfinite(patch.image).all(axis=0)] = 0
        image = torch.from_numpy(values)
        labels = torch.from_numpy(patch.target.astype(np.int64))
        if self.seed is not None:
            generator = np.random.default_rng([self.seed, self.epoch, index])
            image, labels = augment(image, labels, int(generator.integers(8)))
        return image, labels
