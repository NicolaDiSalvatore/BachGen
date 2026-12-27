"""
Check which downloaded chorales can be used, and which already appear in the current data, in any key.

    python -m scripts.check_chorales
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.data.kern import read_kern
from src.evaluate import DATA_PATH, PROJECT_PATH, CopyDetector

FOLDER = PROJECT_PATH / "data" / "external" / "bach-370-chorales"
PASSAGE = 16  # four beats


def passages(piece) -> set[int]:
    """Every four-beat passage, moved to the same key."""
    return {hash(p) for p in CopyDetector.passages_of(np.asarray(piece), PASSAGE)}


def shared_part(first: set[int], second: set[int]) -> float:
    """Share of the shorter piece's passages that the other piece also has."""
    return len(first & second) / max(1, min(len(first), len(second)))


def matches(pieces: dict, others: dict) -> dict:
    """For each piece, how much it shares with every other piece that has any passage in common."""
    index = defaultdict(set)
    for name, content in others.items():
        for passage in content:
            index[passage].add(name)
    result = {}
    for name, content in pieces.items():
        candidates = set().union(*(index[passage] for passage in content if passage in index)) - {name}
        result[name] = {other: shared_part(content, others[other]) for other in candidates}
    return result


def main():
    parser = argparse.ArgumentParser(description="Check the downloaded chorales against the current data")
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--output", type=Path, default=PROJECT_PATH / "outputs" / "chorale_check.json")
    args = parser.parse_args()

    chorales, errors = {}, {}
    for path in sorted(args.folder.glob("*.krn")):
        try:
            chorales[path.stem] = read_kern(path)
        except ValueError as error:
            errors[path.stem] = str(error)
    if not chorales:
        raise SystemExit(f"No readable chorales in {args.folder}: run scripts/download_chorales.py first")
    print(f"Readable: {len(chorales)}, not readable: {len(errors)}")
    for name, error in errors.items():
        print(f"  {name}: {error}")

    new = {name: passages(chorale.grid()[0]) for name, chorale in chorales.items()}
    data = json.loads(DATA_PATH.read_text())
    old = {f"{split}/{i}": passages(piece) for split, pieces in data.items() for i, piece in enumerate(pieces)}
    report = {"errors": errors, "with_old": matches(new, old), "with_each_other": matches(new, new), "old_with_old": matches(old, old)}
    for title, key in [("Downloaded and current data", "with_old"), ("Downloaded with each other", "with_each_other"),
                       ("Current data with itself", "old_with_old")]:
        best = [max(found.values(), default=0) for found in report[key].values()]
        bins = Counter(min(int(value * 10), 9) for value in best)
        print(f"\n{title}: largest part shared with another piece")
        print("  " + "  ".join(f"{b * 10}%+: {bins[b]}" for b in range(10)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1))
    print(f"\nDetails saved to {args.output}")


if __name__ == "__main__":
    main()
