"""
Score how closely generated chorales resemble Bach's.

Each musical feature is a distribution (for example, which melodic intervals are used). The score
compares the generated distribution with the training chorales, then divides by the distance found
for real chorales the model never saw. So 1.0 means "as close to Bach as other real chorales are",
and higher is worse.

    python -m src.evaluate --samples 32
"""

import argparse
import contextlib
import io
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from rendering.midi import sequences_to_midi
from src.data.vocab import START_FORMS
from src.generate import generate_sequences
from src.models.transformer import MusicTransformer, create_model
from src.utils import build_export_data

PROJECT_PATH = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_PATH / "data" / "raw" / "Jsb16thSeparated.json"

VOICE_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
STEPS_PER_BEAT = 4
REPEAT_STEPS = 4 * STEPS_PER_BEAT
# How often the training chorales start in each of these ways, for models that are told the metre
BARS = [form for form in START_FORMS if form != (24, 0)]
BAR_COUNTS = [{(16, 12): 154, (16, 0): 54, (16, 8): 1, (12, 8): 8, (12, 0): 17}[form] for form in BARS]

CHORD_SHAPES = {
    "major": (0, 4, 7), "minor": (0, 3, 7), "diminished": (0, 3, 6), "augmented": (0, 4, 8),
    "dominant 7th": (0, 4, 7, 10), "minor 7th": (0, 3, 7, 10), "major 7th": (0, 4, 7, 11),
    "half-diminished": (0, 3, 6, 10), "diminished 7th": (0, 3, 6, 9),
}
# Bach often leaves the fifth out of these
WITHOUT_FIFTH = {"dominant 7th": (0, 4, 10), "minor 7th": (0, 3, 10), "major 7th": (0, 4, 11)}
CHORD_NAMES = ["one or two notes", *CHORD_SHAPES, "other"]
MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)


def pitch_class_mask(pitch_classes) -> int:
    return sum(1 << (p % 12) for p in set(pitch_classes))


def build_chord_table() -> np.ndarray:
    """Chord type for each of the 4096 possible sets of pitch classes."""
    table = np.full(4096, len(CHORD_NAMES) - 1)
    for mask in range(4096):
        if bin(mask).count("1") <= 2:
            table[mask] = 0
    for name, shape in [*WITHOUT_FIFTH.items(), *CHORD_SHAPES.items()]:
        for root in range(12):
            table[pitch_class_mask(root + p for p in shape)] = CHORD_NAMES.index(name)
    return table


CHORD_TABLE = build_chord_table()
SCALES = np.array([[(p - root) % 12 in MAJOR_SCALE for p in range(12)] for root in range(12)])


def count(values, size: int) -> np.ndarray:
    return np.bincount(np.asarray(values, dtype=int), minlength=size).astype(float)


def extract_features(piece: np.ndarray) -> dict[str, np.ndarray]:
    """Count musical events in one piece: an array of [time steps, 4 voices], with -1 for rests.

    Every feature stays the same when the piece is transposed.
    """
    piece = np.asarray(piece)
    sounding = piece >= 0
    before, after = piece[:-1], piece[1:]
    moved = (before != after) & sounding[:-1] & sounding[1:]
    changed = (before != after).any(axis=1)

    # Two voices that move together from a fifth or octave to the same interval
    parallels = np.zeros(2)
    for high, low in VOICE_PAIRS:
        both = moved[:, high] & moved[:, low]
        first = (before[both, high] - before[both, low]) % 12
        second = (after[both, high] - after[both, low]) % 12
        parallels += count((first == second) & np.isin(first, (0, 7)), 2)

    crossings, spacing = np.zeros(2), np.zeros(3 * 26)
    for pair in range(3):
        both = sounding[:, pair] & sounding[:, pair + 1]
        gaps = piece[both, pair] - piece[both, pair + 1]
        crossings += count(gaps < 0, 2)
        spacing += count(pair * 26 + np.clip(gaps, -1, 24) + 1, 3 * 26)

    melody, lengths = np.zeros(4 * 27), np.zeros(17)
    for voice in range(4):
        steps = (after - before)[moved[:, voice], voice]
        melody += count(voice * 27 + np.clip(steps, -13, 13) + 13, 4 * 27)
        edges = np.flatnonzero(before[:, voice] != after[:, voice]) + 1
        # Skip the first and last note, which the excerpt may cut short
        starts, ends = edges[:-1], edges[1:]
        notes = sounding[starts, voice] if len(starts) else np.zeros(0, dtype=bool)
        lengths += count(np.minimum((ends - starts)[notes], 16), 17)

    pitch_classes = np.zeros((len(piece), 12), dtype=bool)
    for voice in range(4):
        rows = np.flatnonzero(sounding[:, voice])
        pitch_classes[rows, piece[rows, voice] % 12] = True
    chords = CHORD_TABLE[pitch_classes @ (1 << np.arange(12))]
    on_beat = np.arange(len(piece)) % STEPS_PER_BEAT == 0
    off_beat = np.concatenate([[False], changed]) & ~on_beat

    # Notes outside the major scale that fits best, in windows of eight beats
    outside = np.zeros(2)
    for start in range(0, len(piece), 8 * STEPS_PER_BEAT):
        window = pitch_classes[start:start + 8 * STEPS_PER_BEAT].sum(axis=0)
        inside = (SCALES @ window).max()
        outside += np.array([inside, window.sum() - inside])

    # Four-beat passages, starting on a beat, that already appeared in this piece
    seen, repeats = set(), np.zeros(2)
    for start in range(0, len(piece) - REPEAT_STEPS + 1, STEPS_PER_BEAT):
        passage = piece[start:start + REPEAT_STEPS].tobytes()
        repeats[int(passage in seen)] += 1
        seen.add(passage)

    voices_moving = moved.sum(axis=1)
    return {
        "parallel fifths and octaves": parallels,
        "voice crossing": crossings,
        "melodic intervals": melody,
        "spacing between voices": spacing,
        "chords on the beat": count(chords[on_beat], len(CHORD_NAMES)),
        "chords off the beat": count(chords[off_beat], len(CHORD_NAMES)),
        "notes outside the key": outside,
        "note lengths": lengths,
        "rhythm within the beat": count((np.flatnonzero(changed) + 1) % STEPS_PER_BEAT, STEPS_PER_BEAT),
        "voices moving together": count(voices_moving[voices_moving > 0], 5),
        "repeated passages": repeats,
    }


# Features with a plain "how often" answer, shown next to the score
RATES = ["parallel fifths and octaves", "voice crossing", "notes outside the key", "repeated passages"]


def stack_features(pieces: list[np.ndarray]) -> dict[str, np.ndarray]:
    """One row of counts per piece, for each feature."""
    features = [extract_features(piece) for piece in pieces]
    return {name: np.stack([f[name] for f in features]) for name in features[0]}


def to_distribution(counts: np.ndarray) -> np.ndarray:
    total = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)


def distance(counts: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Total variation: the share of events that would have to change, from 0 to 1."""
    result = np.abs(to_distribution(counts) - to_distribution(reference)).sum(axis=-1) / 2
    # A feature that never occurs can't resemble anything
    return np.where(counts.sum(axis=-1) > 0, result, 1.0)


def combine(ratios: np.ndarray) -> np.ndarray:
    """Geometric mean over features. Below 1 is luck, so it can't make up for a weak feature."""
    return np.exp(np.log(np.maximum(ratios, 1.0)).mean(axis=0))


class BachScorer:
    """Compares groups of excerpts with real chorales of the same length."""

    def __init__(self, reference: list, held_out: list, steps: int, group_size: int, resamples: int = 1000, seed: int = 0):
        self.steps = steps
        self.group_size = group_size
        self.resamples = resamples
        self.rng = np.random.default_rng(seed)
        self.reference = {name: rows.sum(axis=0) for name, rows in stack_features(self.excerpts(reference)).items()}
        distances = self.resampled_distances(stack_features(self.excerpts(held_out)))
        self.typical = {name: max(values.mean(), 1e-6) for name, values in distances.items()}

    def excerpts(self, pieces: list) -> list[np.ndarray]:
        """Openings of real pieces, because generated music also starts from the beginning."""
        result = [np.asarray(piece)[:self.steps] for piece in pieces if len(piece) >= self.steps]
        if not result:
            raise ValueError(f"No real chorale has {self.steps} time steps: evaluate shorter samples")
        return result

    def resampled_distances(self, features: dict) -> dict[str, np.ndarray]:
        size = len(next(iter(features.values())))
        picks = self.rng.integers(size, size=(self.resamples, self.group_size))
        return {name: distance(rows[picks].sum(axis=1), self.reference[name]) for name, rows in features.items()}

    def score(self, pieces: list) -> dict:
        features = stack_features([np.asarray(piece)[:self.steps] for piece in pieces])
        ratios = {name: float(distance(rows.sum(axis=0), self.reference[name]) / self.typical[name])
                  for name, rows in features.items()}
        rates = {name: float(to_distribution(features[name].sum(axis=0))[1]) for name in RATES}
        return {"overall": float(combine(np.array(list(ratios.values())))), "features": ratios, "rates": rates}

    def real_range(self, pieces: list) -> tuple[float, float, float]:
        """Overall score for groups of real chorales: 5th percentile, median, 95th percentile."""
        distances = self.resampled_distances(stack_features(self.excerpts(pieces)))
        overall = combine(np.stack([distances[name] / self.typical[name] for name in distances]))
        return tuple(float(v) for v in np.percentile(overall, (5, 50, 95)))


class CopyDetector:
    """Finds the longest passage that also appears in the training chorales, in any key."""

    def __init__(self, pieces: list):
        self.pieces = [np.asarray(piece) for piece in pieces]
        self.passages = {}

    @staticmethod
    def passages_of(piece: np.ndarray, length: int):
        for start in range(len(piece) - length + 1):
            window = piece[start:start + length]
            sounding = window >= 0
            if sounding.any():
                lowest = window[sounding].min()
                yield np.where(sounding, window - lowest, -1).astype(np.int16).tobytes()

    def appears(self, piece: np.ndarray, length: int) -> bool:
        if length not in self.passages:
            self.passages[length] = {hash(p) for real in self.pieces for p in self.passages_of(real, length)}
        return any(hash(p) in self.passages[length] for p in self.passages_of(piece, length))

    def longest_copy(self, piece) -> int:
        """Length in time steps. A copied passage contains shorter ones, so search by halving."""
        piece = np.asarray(piece)
        low, high = 0, len(piece)
        while low < high:
            middle = (low + high + 1) // 2
            if self.appears(piece, middle):
                low = middle
            else:
                high = middle - 1
        return low


def load_model(path: Path) -> MusicTransformer:
    """Load a whole model, an exported model or a training checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, torch.nn.Module):
        return checkpoint.eval()
    if "config" not in checkpoint:
        checkpoint = build_export_data(checkpoint)
    config = dict(checkpoint["config"])
    model = create_model(attention_hidden_dim=config.pop("attention_hidden_size"), **config)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def generate_samples(model, start_pitches: list[int], length: int, seed: int, allow_end: bool = False, **sampling) -> list[tuple]:
    """Pitches of each sample, and which voices start a note at each step (None if the model can't tell)."""
    samples = []
    bars = random.Random(seed).choices(BARS, BAR_COUNTS, k=len(start_pitches))
    for index, pitch in enumerate(start_pitches):
        with contextlib.redirect_stdout(io.StringIO()):
            sequences, starts = generate_sequences(model, length, start_midi_pitch=pitch, seed=seed + index, return_starts=True,
                                                   bar=bars[index], allow_end=allow_end, **sampling)
        samples.append((sequences[0].cpu().numpy(), None if starts[0] is None else starts[0].cpu().numpy()))
        print(f"Generated {index + 1}/{len(start_pitches)}", flush=True)
    return samples


def evaluate(samples: list[np.ndarray], data: dict, seed: int = 0) -> dict:
    steps = min(len(sample) for sample in samples)
    if steps < REPEAT_STEPS:
        raise ValueError(f"Samples need at least {REPEAT_STEPS * 4} tokens")
    scorer = BachScorer(data["train"], data["valid"], steps, len(samples), seed=seed)
    result = scorer.score(samples)
    result["real_bach_range"] = scorer.real_range(data["test"])

    real = scorer.excerpts(data["test"])
    result["real_rates"] = scorer.score(real)["rates"]
    detector = CopyDetector(data["train"])
    result["longest_copy_beats"] = [detector.longest_copy(s[:steps]) / STEPS_PER_BEAT for s in samples]
    result["real_longest_copy_beats"] = [detector.longest_copy(r) / STEPS_PER_BEAT for r in real]
    result["samples"], result["beats"] = len(samples), steps / STEPS_PER_BEAT
    return result


def repeated_note_rate(pitches: np.ndarray, starts: np.ndarray) -> tuple[int, int]:
    """How many notes repeat the one just before them in the same voice, and how many notes there are."""
    before, after = pitches[:-1], pitches[1:]
    return int(((before == after) & starts[1:]).sum()), int(starts.sum())


def evaluate_endings(model, samples: int, length: int, seed: int = 0, **sampling) -> dict:
    """Let a model with an end token finish by itself, and describe how it does. The score can't judge this."""
    if model.vocabulary != 2:
        raise ValueError("This model has no end token")
    bars = random.Random(seed).choices(BARS, BAR_COUNTS, k=samples)
    pieces = []
    for index, bar in enumerate(bars):
        with contextlib.redirect_stdout(io.StringIO()):
            piece = generate_sequences(model, length, start_midi_pitch=None, seed=seed + index, bar=bar, **sampling)[0].numpy()
        # A piece that ends exactly at the limit counts as unfinished
        pieces.append((piece, len(piece) < length // 4))
    finished = [piece for piece, ended in pieces if ended]
    return {"samples": samples, "ended": len(finished), "beats": [len(piece) / STEPS_PER_BEAT for piece in finished],
            "ended_on_a_triad": sum(is_triad(piece[-1]) for piece in finished)}


def is_triad(chord: np.ndarray) -> bool:
    return CHORD_NAMES[CHORD_TABLE[pitch_class_mask(p for p in chord if p >= 0)]] in ("major", "minor")


def evaluate_model(model, data: dict, samples: int, length: int, seed: int = 0, **sampling) -> tuple[dict, list[tuple]]:
    """Generate samples that start from the notes Bach's sopranos start from, and score them."""
    real_starts = [piece[0][0] for piece in data["train"] if piece[0][0] >= 0]
    start_pitches = random.Random(seed).choices(real_starts, k=samples)
    generated = generate_samples(model, start_pitches, length, seed, **sampling)
    result = evaluate([pitches for pitches, _ in generated], data, seed)
    if model.vocabulary == 2:
        repeated, notes = np.sum([repeated_note_rate(*sample) for sample in generated], axis=0)
        result["repeated_notes"] = float(repeated / notes)
    return result, generated


def print_report(result: dict):
    low, median, high = result["real_bach_range"]
    print(f"\n{result['samples']} samples of {result['beats']:g} beats. 1.0 = as close to Bach as other real chorales.\n")
    print(f"OVERALL SCORE  {result['overall']:.2f}   (real chorales: {median:.2f}, usually {low:.2f} to {high:.2f})\n")
    for name, ratio in sorted(result["features"].items(), key=lambda item: -item[1]):
        rate = ""
        if name in result["rates"]:
            rate = f"   {result['rates'][name]:.1%}, real {result['real_rates'][name]:.1%}"
        print(f"  {name:<30}{ratio:6.2f}{rate}")
    if "repeated_notes" in result:
        print(f"\nRepeated notes: {result['repeated_notes']:.1%} (real chorales: about 13%). The score can't see them.")
    if "endings" in result:
        endings = result["endings"]
        beats = f", after a median of {np.median(endings['beats']):g} beats" if endings["beats"] else ""
        print(f"Endings: {endings['ended']} of {endings['samples']} pieces ended by themselves{beats}, "
              f"{endings['ended_on_a_triad']} on a major or minor chord (real chorales: median 48 beats)")
    copies, real = result["longest_copy_beats"], result["real_longest_copy_beats"]
    print(f"\nLongest passage also found in the training chorales: median {np.median(copies):g} beats, "
          f"most {max(copies):g} (real chorales: median {np.median(real):g}, most {max(real):g})")


def main():
    parser = argparse.ArgumentParser(description="Score how closely generated chorales resemble Bach's")
    parser.add_argument("--model", type=Path, default=PROJECT_PATH / "deploy" / "model.pth")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--length", type=int, default=256, help="Tokens per sample: 16 for each beat")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--endings", type=int, default=0,
                        help="Also let this many pieces end by themselves, up to 80 beats. Slow, only for models with an end token")
    parser.add_argument("--output", type=Path, default=PROJECT_PATH / "outputs" / "evaluation",
                        help="Folder for the report and the MIDI files")
    args = parser.parse_args()
    if args.samples < 1 or args.length < REPEAT_STEPS * 4:
        parser.error(f"--samples must be at least 1 and --length at least {REPEAT_STEPS * 4}")

    with open(DATA_PATH) as f:
        data = json.load(f)
    if args.length // 4 > max(len(piece) for piece in data["train"]):
        parser.error("--length is longer than every real chorale")

    sampling = {"temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p}
    model = load_model(args.model)
    if args.endings and model.vocabulary != 2:
        parser.error("--endings needs a model with an end token")
    result, samples = evaluate_model(model, data, args.samples, args.length, args.seed, **sampling)
    if args.endings:
        result["endings"] = evaluate_endings(model, args.endings, min(80 * 16, model.seq_len // 4 * 4 - 4), args.seed, **sampling)
    result["settings"] = {"model": str(args.model), "length": args.length, "seed": args.seed, **sampling}
    print_report(result)

    folder = args.output / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(result, indent=2))
    with contextlib.redirect_stdout(io.StringIO()):
        sequences_to_midi([torch.tensor(pitches) for pitches, _ in samples], folder, starts=[starts for _, starts in samples])
    print(f"\nReport and MIDI files saved to {folder}")


if __name__ == "__main__":
    main()
