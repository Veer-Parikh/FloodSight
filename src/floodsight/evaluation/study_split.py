"""Matched-size leave-one-event-out and seen-event chip diagnostics."""

from collections import defaultdict

import numpy as np


def study_folds(chips, seed, diagnostic=False):
    """Partition all chips once as outer test, with disjoint inner validation."""
    groups = defaultdict(list)
    for chip in chips:
        groups[chip["event_id"]].append(chip["chip_id"])
    ordered = sorted(groups)
    if len(ordered) < 7 or any(len(groups[event]) != 3 for event in ordered):
        raise ValueError("study requires at least seven events of three chips each")
    rng = np.random.default_rng(seed)
    test = [[] for _ in ordered]
    for index, event in enumerate(ordered):
        members = sorted(groups[event])
        if diagnostic:
            for offset, chip in enumerate(rng.permutation(members).tolist()):
                test[(index + offset) % len(ordered)].append(chip)
        else:
            test[index] = members
    all_ids = {chip for members in test for chip in members}
    distance = 3 if diagnostic else 1
    return [
        {"name": f"chip-{index:02d}" if diagnostic else event,
         "test": sorted(members),
         "validation": sorted(test[(index + distance) % len(test)]),
         "train": sorted(all_ids - set(members) - set(test[(index + distance) % len(test)]))}
        for index, (event, members) in enumerate(zip(ordered, test, strict=True))
    ]
