import json

import numpy as np
import pretty_midi
import pytest

from src import blind_test
from src.models.transformer import create_model

SIZES = dict(vocab_size=60, seq_len=48, attention_hidden_dim=16, feedforward_hidden_dim=16,
             num_decoder_layers=1, num_attention_heads=2)


def test_answer_key_matches_the_files(tmp_path, monkeypatch):
    # Each fake model always sings its own pitch
    monkeypatch.setattr(blind_test, "generate_samples",
                        lambda pitch, starts, length, seed: [(np.full((length // 4, 4), pitch), None) for _ in starts])
    folder = tmp_path / "test"
    blind_test.make_test({"low": 50, "high": 70}, [60] * 30, 16, 0, folder)

    key = json.loads((folder / "answer_key.json").read_text())
    assert len(key) == 30 and len(list((folder / "listen").iterdir())) == 60
    for number, pair in enumerate(key, start=1):
        assert set(pair.values()) == {"low", "high"}
        for label, name in pair.items():
            midi = pretty_midi.PrettyMIDI(str(folder / "listen" / f"pair{number:02}_{label}.mid"))
            assert midi.instruments[0].notes[0].pitch == {"low": 50, "high": 70}[name]
    # The order varies: all 30 the same way round would happen once in 500 million tests
    assert len({pair["A"] for pair in key}) == 2


def test_works_with_both_kinds_of_model(tmp_path):
    models = {str(position): create_model(musical_position=position, **SIZES) for position in (False, True)}
    blind_test.make_test(models, [60, 62], 32, 0, tmp_path / "test")
    assert len(list((tmp_path / "test" / "listen").glob("*.mid"))) == 4


def test_count_wins():
    key = [{"A": "x", "B": "y"}, {"A": "y", "B": "x"}, {"A": "x", "B": "y"}]
    assert blind_test.count_wins(key, "abn") == {"x": 2, "y": 0}
    for wrong in ("AB", "ABAB", "ABC"):
        with pytest.raises(ValueError):
            blind_test.count_wins(key, wrong)


def test_chance_of_luck():
    assert blind_test.chance_of_luck({"x": 9, "y": 1}) == pytest.approx(22 / 1024)
    assert blind_test.chance_of_luck({"x": 5, "y": 5}) == 1
    assert blind_test.chance_of_luck({"x": 0, "y": 0}) == 1
