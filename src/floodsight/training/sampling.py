"""Allocate fixed CPU batches to tiles with rare-label support."""

import numpy as np
from torch.utils.data import Sampler


class StratifiedTiles(Sampler):
    """Reserve a third of an epoch for each supported water subtype."""

    def __init__(self, support, count, seed):
        if support.ndim != 2 or support.shape[1] != 3 or not len(support) or count < 3:
            raise ValueError("expected nonempty N×3 support counts and at least three draws")
        self.count, self.seed, self.epoch = count, seed, 0
        self.all_tiles = np.arange(len(support))
        threshold = np.maximum(1, np.ceil(support.sum(axis=1) * 0.01))
        self.water_tiles = [np.flatnonzero(support[:, code] >= threshold) for code in (1, 2)]

    def __len__(self):
        return self.count

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        quota = self.count // 3
        choices = [rng.choice(pool, quota, replace=len(pool) < quota)
                   for pool in self.water_tiles if len(pool)]
        remaining = self.count - sum(map(len, choices))
        choices.append(rng.choice(self.all_tiles, remaining, replace=len(self.all_tiles) < remaining))
        sequence = np.concatenate(choices)
        rng.shuffle(sequence)
        return iter(sequence.tolist())
