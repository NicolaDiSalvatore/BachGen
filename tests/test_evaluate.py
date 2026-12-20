import json

import numpy as np
import pytest
import torch

from src import evaluate
from src.evaluate import BachScorer, CopyDetector, extract_features
from src.models.transformer import MusicTransformer

STEPS = 64


@pytest.fixture(scope="module")
def data():
    with open(evaluate.DATA_PATH) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def scorer(data):
    return BachScorer(data["train"], data["valid"], STEPS, group_size=32, resamples=200)


@pytest.fixture(scope="module")
def real(data):
    return [np.array(piece)[:STEPS] for piece in data["test"][:32]]


def hold(*chords):
    """Each chord lasts one beat."""
    return np.repeat(np.array(chords), 4, axis=0)


def test_counts_parallel_fifths():
    # Soprano and alto move from one fifth to another; tenor and bass stay
    parallel = extract_features(hold([67, 60, 52, 48], [69, 62, 52, 48]))
    assert parallel["parallel fifths and octaves"].tolist() == [0, 1]
    # The same fifth, but only one voice moves away from it
    oblique = extract_features(hold([67, 60, 52, 48], [69, 60, 52, 48]))
    assert oblique["parallel fifths and octaves"].sum() == 0


def test_recognises_chords_and_crossing():
    features = extract_features(hold([72, 67, 64, 48], [71, 67, 65, 43], [60, 64, 55, 48]))
    chords = dict(zip(evaluate.CHORD_NAMES, features["chords on the beat"]))
    assert chords["major"] == 2
    assert chords["dominant 7th"] == 1
    assert features["voice crossing"][1] == 4  # the last chord, with the alto above the soprano


def test_note_lengths_skip_cut_notes_and_rests():
    soprano = [60] * 4 + [62] * 2 + [-1] * 3 + [64] * 8 + [65] * 4
    piece = np.column_stack([soprano, *[[50 - v] * len(soprano) for v in range(3)]])
    lengths = extract_features(piece)["note lengths"]
    assert {int(i): int(lengths[i]) for i in np.flatnonzero(lengths)} == {2: 1, 8: 1}


def test_transposing_changes_nothing(real):
    for piece in real[:5]:
        higher = np.where(piece >= 0, piece + 5, piece)
        for name, counts in extract_features(piece).items():
            np.testing.assert_array_equal(counts, extract_features(higher)[name], err_msg=name)


def test_real_bach_scores_close_to_one(scorer, data, real):
    low, median, high = scorer.real_range(data["test"])
    assert 1.0 <= low <= median <= high < 1.6
    assert scorer.score(real)["overall"] < 1.6


def damage(piece, kind, rng):
    piece = piece.copy()
    if kind == "shuffled in time":
        return rng.permutation(piece)
    if kind == "voices out of step":
        return np.column_stack([np.roll(piece[:, voice], 10 * voice) for voice in range(4)])
    if kind == "some wrong notes":
        wrong = (rng.random(piece.shape) < 0.1) & (piece >= 0)
        return np.where(wrong, piece + rng.integers(-3, 4, piece.shape), piece)
    return np.tile(piece[:16], (4, 1))  # one passage over and over


@pytest.mark.parametrize("kind", ["shuffled in time", "voices out of step", "some wrong notes", "looped"])
def test_damaged_bach_scores_worse(scorer, data, real, kind):
    rng = np.random.default_rng(0)
    damaged = scorer.score([damage(piece, kind, rng) for piece in real])
    assert damaged["overall"] > scorer.real_range(data["test"])[2]


def test_finds_copied_passage_in_another_key(data):
    detector = CopyDetector(data["train"][:20])
    original = np.array(data["train"][3])[20:60]
    copied = np.where(original >= 0, original + 2, original)
    noise = np.random.default_rng(0).integers(40, 80, (20, 4))
    assert detector.longest_copy(np.concatenate([noise, copied, noise])) >= 40
    assert detector.longest_copy(noise) < 4


def test_command_line_scores_exported_model(monkeypatch, tmp_path, capsys):
    torch.manual_seed(0)
    config = dict(vocab_size=60, seq_len=64, feedforward_hidden_dim=16, num_decoder_layers=1, num_attention_heads=2)
    model = MusicTransformer(attention_hidden_dim=16, **config)
    torch.save({"model_state_dict": model.state_dict(), "config": {"attention_hidden_size": 16, **config}},
               tmp_path / "model.pth")
    monkeypatch.setattr("sys.argv", ["evaluate", "--model", str(tmp_path / "model.pth"), "--samples", "2",
                                     "--length", "64", "--output", str(tmp_path / "out")])
    evaluate.main()

    assert "OVERALL SCORE" in capsys.readouterr().out
    report = json.loads(next(tmp_path.glob("out/*/report.json")).read_text())
    assert report["overall"] > 1.6  # an untrained model is nothing like Bach
    assert len(list(tmp_path.glob("out/*/midi/*.mid"))) == 2
