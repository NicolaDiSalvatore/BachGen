"""The dataset made by scripts.build_dataset, for either vocabulary."""

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.data.vocab import FIRST_PITCH, HIGHEST_PITCH, LOWEST_PITCH, REST_PITCH, encode_chorale, encode_pitch

CHORALES_PATH = Path(__file__).resolve().parents[2] / "data" / "external" / "chorales.json"
MAX_SHIFT = 6


def has_steady_bars(chorale: dict) -> bool:
    """Whether every place in the bar follows from the first one. False if the metre changes on the way."""
    length, first = chorale["bar_length"][0], chorale["bar_place"][0]
    return (all(other == length for other in chorale["bar_length"])
            and all(place == (first + step) % length for step, place in enumerate(chorale["bar_place"])))


class ChoraleDataset(Dataset):
    """Both vocabularies get the same chorales, so that their models can be compared."""

    def __init__(self, split: str, vocabulary: int, augment: bool = False, path: Path = CHORALES_PATH):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} is missing: run scripts.download_chorales, then scripts.build_dataset")
        self.chorales = [chorale for chorale in json.loads(Path(path).read_text())[split] if has_steady_bars(chorale)]
        self.vocabulary = vocabulary
        self.augment = augment
        pitches = [p for chorale in self.chorales for step in chorale["pitches"] for p in step if p != REST_PITCH]
        if min(pitches) - MAX_SHIFT < LOWEST_PITCH or max(pitches) + MAX_SHIFT > HIGHEST_PITCH:
            raise ValueError("Some pitches don't fit the vocabulary")

    def __len__(self):
        return len(self.chorales)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        chorale = self.chorales[index]
        shift = random.randint(-MAX_SHIFT, MAX_SHIFT) if self.augment else 0
        if self.vocabulary == 1:
            tokens = torch.tensor([[encode_pitch(p if p == REST_PITCH else p + shift, LOWEST_PITCH) for p in step]
                                   for step in chorale["pitches"]])
        else:
            tokens = torch.tensor(encode_chorale(chorale["pitches"], chorale["starts"], chorale["bar_length"][0], chorale["bar_place"][0]))
            tokens = torch.where(tokens >= FIRST_PITCH, tokens + shift, tokens)
        return tokens, len(tokens)

    def get_max_seq_len(self) -> int:
        steps = max(len(chorale["pitches"]) for chorale in self.chorales)
        return 4 * steps + (2 if self.vocabulary == 2 else 0)
