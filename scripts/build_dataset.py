"""
Build the training data from the downloaded chorales, keeping related pieces in the same split.

    python scripts/download_chorales.py
    python -m scripts.build_dataset

Sapp's edition comes first, and music21 adds chorales it doesn't have. A chorale related to one of the current
validation or test pieces, in any key, stays out of training, so scores remain fair.
The result contains music under the licences described in download_chorales.py: don't commit it.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.check_chorales import FOLDER, matches, passages, shared_part
from scripts.download_chorales import EXTERNAL_DIR, MUSIC21_DIR
from src.data.kern import Chorale, read_kern
from src.data.musicxml import read_mxl
from src.evaluate import DATA_PATH, CopyDetector

SAME = 0.9  # share of passages in common: the same piece twice
RELATED = 0.2  # versions of one piece
MAX_OFF_GRID = 4  # a few notes shorter than a 16th are rounded away, more would change the music
MAX_STEPS = 640  # the longest piece the current model accepts
CHANGES = 12  # length of the passages compared without rhythm
SPLITS = ["test", "valid", "train"]  # a group goes to the first one that any of its pieces is already in


def problem(chorale: Chorale) -> str | None:
    if chorale.length > MAX_STEPS:
        return "too long"
    if chorale.off_grid() > MAX_OFF_GRID:
        return "many notes shorter than a 16th"
    if chorale.length.denominator > 1:
        return "doesn't end on a 16th note"
    if chorale.bars()[2]:
        return "irregular bars"
    return None


def read_all(sources: list[tuple[str, list[Path], callable]]) -> tuple[dict[str, Chorale], dict[str, str]]:
    chorales, skipped = {}, {}
    for source, paths, read in sources:
        for path in paths:
            name = f"{source}/{path.stem}"
            try:
                chorale = read(path)
                reason = problem(chorale)
            except ValueError as error:
                reason = f"unreadable: {error}"
            if reason:
                skipped[name] = reason
            else:
                chorales[name] = chorale
    return chorales, skipped


def fingerprints(piece) -> tuple[set[int], set[int]]:
    """The piece's passages with and without rhythm. Editions sometimes write the same music in other note values."""
    piece = np.asarray(piece)
    changes = piece[np.concatenate([[True], (piece[1:] != piece[:-1]).any(axis=1)])]
    return passages(piece), {hash(p) for p in CopyDetector.passages_of(changes, CHANGES)}


def similarity(first: tuple, second: tuple) -> float:
    return max(shared_part(a, b) for a, b in zip(first, second))


def select(contents: dict[str, tuple], main_source: str) -> tuple[list[str], dict[str, str]]:
    """Drop repeated pieces, and pieces from other sources that the main one already has in some version."""
    chosen, skipped = [], {}
    for name in contents:
        limit = SAME if name.startswith(main_source + "/") else RELATED
        twin = next((other for other in chosen if similarity(contents[name], contents[other]) >= limit), None)
        if twin:
            skipped[name] = f"already have {twin}"
        else:
            chosen.append(name)
    return chosen, skipped


def assign_splits(new: dict[str, tuple], old: dict[str, tuple]) -> dict[str, str]:
    """Put related pieces together. Old names look like "valid/12", which says where that piece already is."""
    everything = {**new, **old}
    parent = {name: name for name in everything}

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for kind in range(2):
        contents = {name: prints[kind] for name, prints in everything.items()}
        for name, found in matches(contents, contents).items():
            for other, share in found.items():
                if share >= RELATED:
                    parent[find(name)] = find(other)

    known = defaultdict(set)
    for name in old:
        known[find(name)].add(name.split("/")[0])
    return {name: next((split for split in SPLITS if split in known[find(name)]), "train") for name in new}


def to_record(name: str, chorale: Chorale) -> dict:
    pitches, starts = chorale.grid()
    places, lengths, _ = chorale.bars()
    fermatas = [int(f) for f in chorale.fermatas()]
    return {"name": name, "pitches": pitches, "starts": [[int(s) for s in step] for step in starts],
            "bar_place": places, "bar_length": lengths, "fermata": fermatas if any(fermatas) else None}  # None: this edition doesn't mark them


def main():
    parser = argparse.ArgumentParser(description="Build the training data from the downloaded chorales")
    parser.add_argument("--output", type=Path, default=EXTERNAL_DIR / "chorales.json")
    args = parser.parse_args()

    chorales, skipped = read_all([("sapp", sorted(FOLDER.glob("*.krn")), read_kern),
                                  ("music21", sorted(MUSIC21_DIR.glob("*.mxl")), read_mxl)])
    if not all(any(name.startswith(source) for name in chorales) for source in ("sapp/", "music21/")):
        raise SystemExit("Chorales are missing: run scripts/download_chorales.py first")
    contents = {name: fingerprints(chorale.grid()[0]) for name, chorale in chorales.items()}
    chosen, repeated = select(contents, "sapp")
    skipped |= repeated

    data = json.loads(DATA_PATH.read_text())
    old = {f"{split}/{i}": fingerprints(piece) for split, pieces in data.items() for i, piece in enumerate(pieces)}
    splits = assign_splits({name: contents[name] for name in chosen}, old)

    result = {split: [to_record(name, chorales[name]) for name in chosen if splits[name] == split] for split in reversed(SPLITS)}
    result["skipped"] = skipped
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(",", ":")))

    for split in reversed(SPLITS):
        sources = Counter(record["name"].split("/")[0] for record in result[split])
        print(f"{split:<6}{len(result[split]):4} chorales, {sum(len(r['pitches']) for r in result[split]):6} steps   {dict(sources)}")
    print("Skipped:", dict(Counter(reason.split(" sapp/")[0].split(" music21/")[0].split(": Bar")[0] for reason in skipped.values())))
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
