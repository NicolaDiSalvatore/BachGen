import json
import random

import numpy as np
import pretty_midi
import pytest
import torch
from fastapi.testclient import TestClient
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader

from api import main as api_main
from rendering.midi import sequences_to_midi
from src import train
from src.data.chorales import CHORALES_PATH, ChoraleDataset
from src.data.dataloader import collate_fn
from src.data.vocab import END, FIRST_PITCH, HIGHEST_PITCH, HOLD, LOWEST_PITCH, PAD, REST, decode_chorale, encode_chorale, get_vocab_size, start_token
from src.evaluate import evaluate_endings, generate_samples, load_model, repeated_note_rate
from src.generate import generate_sequences, get_start_pitch_range
from src.models.transformer import BarMusicTransformer, create_model
from src.utils import build_export_data
from tests.test_training_loop import make_config, no_mlflow, same_weights  # noqa: F401

VOCAB_SIZE = get_vocab_size(LOWEST_PITCH, HIGHEST_PITCH, 2)
SIZES = dict(vocab_size=VOCAB_SIZE, seq_len=130, attention_hidden_dim=16, feedforward_hidden_dim=16,
             num_decoder_layers=1, num_attention_heads=2)


def make_chorale(steps=12, bar=(16, 12), seed=0):
    """Random notes, with held, repeated and silent ones."""
    rng = random.Random(seed)
    pitches, starts = [], []
    for step in range(steps):
        row = [(rng.randint(48, 70), True) if step == 0 else
               rng.choice([(pitches[-1][v], False), (pitches[-1][v], pitches[-1][v] >= 0), (rng.randint(48, 70), True), (-1, False)])
               for v in range(4)]
        pitches.append([p for p, _ in row])
        starts.append([int(p >= 0 and s) for p, s in row])
    length, first = bar
    return {"name": str(seed), "pitches": pitches, "starts": starts, "bar_length": [length] * steps,
            "bar_place": [(first + step) % length for step in range(steps)], "fermata": None}


@pytest.fixture
def model():
    torch.manual_seed(0)
    return create_model(vocabulary=2, **SIZES).eval()


@pytest.fixture
def data_path(tmp_path):
    bars = [(16, 12), (12, 8), (16, 0)]
    data = {split: [make_chorale(4 * (i + 2), bars[i], seed=i + shift) for i in range(3)]
            for shift, split in enumerate(("train", "valid", "test"))}
    path = tmp_path / "chorales.json"
    path.write_text(json.dumps(data))
    return path


def test_tokens_tell_held_and_repeated_notes_apart():
    tokens = encode_chorale([[60, 55, 50, -1], [60, 55, 52, -1]], [[1, 1, 1, 0], [0, 1, 1, 0]], 16, 12)
    note = FIRST_PITCH - LOWEST_PITCH
    assert tokens == [start_token(16, 12), note + 60, note + 55, note + 50, REST, HOLD, note + 55, note + 52, REST, END]


def assert_survives(chorale):
    tokens = encode_chorale(chorale["pitches"], chorale["starts"], chorale["bar_length"][0], chorale["bar_place"][0])
    pitches, starts = decode_chorale(tokens)
    assert pitches == chorale["pitches"] and starts == chorale["starts"]


def test_encoding_can_be_undone():
    for seed in range(20):
        assert_survives(make_chorale(seed=seed))


@pytest.mark.skipif(not CHORALES_PATH.exists(), reason="the chorales aren't downloaded")
def test_every_real_chorale_survives_encoding():
    for split, count in (("train", 235), ("valid", 75), ("test", 78)):
        chorales = ChoraleDataset(split, vocabulary=2).chorales
        assert len(chorales) == count
        for chorale in chorales:
            assert_survives(chorale)


def test_both_vocabularies_get_the_same_music(data_path):
    data = json.loads(data_path.read_text())
    changing = make_chorale(8)
    changing["bar_length"][-1] = 12
    data["train"].append(changing)  # its metre changes, so neither vocabulary uses it
    data_path.write_text(json.dumps(data))
    old, new = (ChoraleDataset("train", vocabulary, augment=True, path=data_path) for vocabulary in (1, 2))
    assert len(old) == len(new) == 3
    for index in range(3):
        random.seed(index)
        first = old[index][0]
        random.seed(index)
        second = decode_chorale(new[index][0].tolist())[0]
        assert torch.where(first == 1, -1, first - 2 + LOWEST_PITCH).tolist() == second


def test_model_knows_which_note_is_held(model):
    a, b, c = (FIRST_PITCH + n for n in (10, 20, 30))
    notes = torch.tensor([[a, b, REST, c, HOLD, HOLD, REST, b, HOLD, a, c, HOLD, HOLD, END, PAD]])
    assert model.sounding_tokens(notes).tolist() == [[a, b, REST, c, a, b, REST, b, a, a, c, b, a, END, PAD]]


@pytest.mark.parametrize("bar, first_same", [((16, 12), 64), ((12, 8), 48), ((24, 0), 96)])
def test_embedding_depends_on_voice_and_place_in_bar(model, bar, first_same):
    tokens = torch.tensor([[start_token(*bar)] + [FIRST_PITCH] * 120])
    same_note = model.embed(tokens)[0, 1:]
    matches = [i for i in range(120) if torch.allclose(same_note[0], same_note[i], atol=1e-6)]
    assert matches == list(range(0, 120, first_same))


def test_upbeat_and_first_bar_line_up(model):
    upbeat = model.embed(torch.tensor([[start_token(16, 12)] + [FIRST_PITCH] * 100]))[0, 1:]
    downbeat = model.embed(torch.tensor([[start_token(16, 0)] + [FIRST_PITCH] * 100]))[0, 1:]
    torch.testing.assert_close(upbeat[16:100], downbeat[:84])


def test_later_tokens_do_not_affect_earlier_ones(model):
    chorale = encode_chorale(*(make_chorale(12)[key] for key in ("pitches", "starts")), 16, 12)
    tokens = torch.tensor([chorale])
    for cut in (5, 18, 31):
        changed = tokens.clone()
        changed[:, cut:] = torch.randint(0, VOCAB_SIZE, changed[:, cut:].shape)
        with torch.no_grad():
            torch.testing.assert_close(model(tokens)[:, :cut], model(changed)[:, :cut])
            torch.testing.assert_close(model(tokens)[:, :cut], model(tokens[:, :cut]))


def test_generated_tokens_always_make_sense(model):
    sequences, starts = generate_sequences(model, 64, start_midi_pitch=67, top_p=0, num_sequences=5, seed=1, return_starts=True, allow_end=False)
    for pitches, new in zip(sequences, starts):
        assert pitches.shape == new.shape == (16, 4)
        assert pitches[0, 0] == 67 and new[0, 0]
        # Encoding fails or changes the music if a note is held that never started
        assert decode_chorale(encode_chorale(pitches.tolist(), new.tolist(), 16, 12)) == (pitches.tolist(), new.tolist())
        assert not (new & (pitches < 0)).any()
        assert ((pitches[1:] == pitches[:-1]) | new[1:] | (pitches[1:] < 0)).all()


def test_generation_stops_at_the_end_token(model):
    # A model that always wants to end
    model.register_forward_hook(lambda module, inputs, logits: logits + 100 * torch.nn.functional.one_hot(torch.tensor(END), VOCAB_SIZE))
    assert len(generate_sequences(model, 64, start_midi_pitch=None, seed=0)[0]) == 1  # a piece has at least one step
    assert len(generate_sequences(model, 64, start_midi_pitch=None, seed=0, allow_end=False)[0]) == 16
    assert evaluate_endings(model, 2, 64)["ended"] == 2


def test_start_pitch_range(model):
    assert get_start_pitch_range(model) == (LOWEST_PITCH, HIGHEST_PITCH)
    for pitch in (LOWEST_PITCH, HIGHEST_PITCH):
        assert generate_sequences(model, 8, start_midi_pitch=pitch, seed=0)[0][0, 0] == pitch
    with pytest.raises(ValueError):
        generate_sequences(model, 8, start_midi_pitch=HIGHEST_PITCH + 1)


def test_samples_for_scoring_have_the_same_length(model):
    samples = generate_samples(model, [60, 62], 32, seed=0)
    assert [pitches.shape for pitches, _ in samples] == [(8, 4), (8, 4)]
    old = generate_samples(create_model(musical_position=True, **{**SIZES, "vocab_size": 60}).eval(), [60], 32, seed=0)
    assert old[0][0].shape == (8, 4) and old[0][1] is None


def test_repeated_note_rate():
    pitches = np.array([[60, 50, 50, 50], [60, 50, 50, -1], [60, 52, 50, -1]])
    starts = np.array([[1, 1, 1, 1], [1, 0, 0, 0], [0, 1, 1, 0]], dtype=bool)
    assert repeated_note_rate(pitches, starts) == (2, 7)


def test_midi_plays_repeated_notes_again(tmp_path):
    pitches = torch.tensor([[60, 55, 52, 48]] * 4)
    starts = torch.tensor([[1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    joined, repeated = sequences_to_midi([pitches, pitches], tmp_path, return_output_paths=True, starts=[None, starts])
    assert [len(voice.notes) for voice in pretty_midi.PrettyMIDI(str(joined)).instruments] == [1, 1, 1, 1]
    voices = pretty_midi.PrettyMIDI(str(repeated)).instruments
    assert [len(voice.notes) for voice in voices] == [2, 1, 1, 1]
    first, second = voices[0].notes
    assert first.end < second.start


def run_training(folder, data_path, epochs, resume=False):
    train.set_seed(0)
    sets = [ChoraleDataset(split, 2, augment=split == "train", path=data_path) for split in ("train", "valid")]
    return train.train_and_validate(
        make_config(epochs=epochs, vocabulary=2), folder, CrossEntropyLoss(ignore_index=0, label_smoothing=0.1),
        DataLoader(sets[0], batch_size=2, shuffle=True, collate_fn=collate_fn), DataLoader(sets[1], batch_size=2, collate_fn=collate_fn),
        VOCAB_SIZE, 130, "run", folder / "run" if resume else None, 1)[0]


def test_resumed_run_matches_uninterrupted_run(tmp_path, data_path):
    for folder, stages in ((tmp_path / "full", [3]), (tmp_path / "interrupted", [1, 3])):
        for index, epochs in enumerate(stages):
            run_training(folder, data_path, epochs, resume=index > 0)
    full, interrupted = (torch.load(tmp_path / name / "run" / "checkpoints" / "last.pth", weights_only=False)
                         for name in ("full", "interrupted"))
    assert same_weights(full["model_state_dict"], interrupted["model_state_dict"])


def test_trained_model_works_in_the_api(tmp_path, data_path, monkeypatch):
    trained = run_training(tmp_path, data_path, epochs=1)
    path = tmp_path / "run" / "checkpoints" / "best_val.pth"
    assert type(load_model(path)) is BarMusicTransformer

    (tmp_path / "deploy").mkdir()
    (tmp_path / "resources").mkdir()
    (tmp_path / "resources" / "052_Florestan_Ahh_Choir.sf2").touch()
    torch.save(build_export_data(torch.load(path, weights_only=False)), tmp_path / "deploy" / "model.pth")
    monkeypatch.setattr(api_main, "project_path", tmp_path)
    with TestClient(api_main.app) as client:
        assert type(api_main.model) is BarMusicTransformer
        assert same_weights(api_main.model.state_dict(), trained.cpu().state_dict())
        assert client.post("/api/generate", json={"sequence_length": 32, "start_pitch": 60, "seed": 1}).status_code == 200
        assert client.post("/api/generate", json={"sequence_length": 32, "start_pitch": 100}).status_code == 422
