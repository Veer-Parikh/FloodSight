"""Build an explicit event-disjoint split from a local inventory."""

import hashlib
import json


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def event_split(manifest, events_by_fold):
    """Assign every chip by event and return a versioned split manifest."""
    fold_names = ("train", "validation", "test")
    if events_by_fold.keys() != set(fold_names):
        raise ValueError("split requires train, validation and test folds")

    chips = sorted(manifest["chips"], key=lambda chip: chip["chip_id"])
    known_events = {chip["event_id"] for chip in chips}
    assignments = {}
    folds = {}
    for name in fold_names:
        events = sorted(events_by_fold[name])
        for event in events:
            if event not in known_events:
                raise ValueError(f"unknown event {event!r}")
            if event in assignments:
                raise ValueError(f"event {event!r} has multiple assignments")
            assignments[event] = name
        folds[name] = {"event_ids": events, "chip_ids": []}

    unassigned = known_events - assignments.keys()
    if unassigned:
        raise ValueError(f"unassigned events: {sorted(unassigned)}")
    if any(not fold["event_ids"] for fold in folds.values()):
        raise ValueError("every fold must contain at least one event")
    for chip in chips:
        folds[assignments[chip["event_id"]]]["chip_ids"].append(chip["chip_id"])

    split = {
        "release": manifest["release"],
        "inventory_sha256": _digest({**manifest, "chips": chips}),
        "folds": folds,
    }
    return {**split, "split_sha256": _digest(split)}
