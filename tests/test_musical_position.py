import pytest
import torch
from fastapi.testclient import TestClient
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader

from api import main as api_main
from src import train
from src.data.dataloader import collate_fn
from src.evaluate import load_model
from src.models.transformer import MusicTransformer, PositionalMusicTransformer, create_model
from src.utils import build_export_data
from tests.test_training_loop import MAX_SEQ_LEN, VOCAB_SIZE, Chorales, make_config, no_mlflow  # noqa: F401

SIZES = dict(vocab_size=VOCAB_SIZE, seq_len=48, attention_hidden_dim=16, feedforward_hidden_dim=16,
             num_decoder_layers=1, num_attention_heads=2)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return create_model(musical_position=True, **SIZES).eval()


def test_position_is_optional():
    assert type(create_model(**SIZES)) is MusicTransformer


def test_embedding_depends_on_voice_and_place_in_beat(model):
    same_note = model.embed(torch.full((1, 32), 5))[0]
    for index in range(32):
        # The pattern repeats after 4 voices x 4 sixteenth notes, and never earlier
        matches = [other for other in range(32) if torch.allclose(same_note[index], same_note[other])]
        assert matches == [index % 16, index % 16 + 16]


def test_later_notes_do_not_affect_earlier_ones(model):
    tokens = torch.randint(0, VOCAB_SIZE, (1, 40))
    changed = tokens.clone()
    changed[:, 25:] = (changed[:, 25:] + 1) % VOCAB_SIZE
    with torch.no_grad():
        torch.testing.assert_close(model(tokens)[:, :25], model(changed)[:, :25])


def run_training(folder, epochs, resume=False):
    train.set_seed(0)
    return train.train_and_validate(
        make_config(epochs=epochs, musical_position=True), folder, CrossEntropyLoss(ignore_index=0),
        DataLoader(Chorales(True), batch_size=2, shuffle=True, collate_fn=collate_fn),
        DataLoader(Chorales(False), batch_size=2, collate_fn=collate_fn),
        VOCAB_SIZE, MAX_SEQ_LEN, "run", folder / "run" if resume else None, 1)[0]


def same_output(first, second):
    tokens = torch.randint(0, VOCAB_SIZE, (1, 20))
    with torch.no_grad():
        return torch.allclose(first.cpu().eval()(tokens), second.cpu().eval()(tokens))


def test_survives_training_resuming_and_export(tmp_path, monkeypatch):
    run_training(tmp_path, epochs=1)
    trained = run_training(tmp_path, epochs=2, resume=True)
    assert type(trained) is PositionalMusicTransformer
    checkpoint_path = tmp_path / "run" / "checkpoints" / "best_val.pth"
    assert same_output(load_model(checkpoint_path), trained)

    # The API loads the exported file when it starts
    (tmp_path / "deploy").mkdir()
    (tmp_path / "resources").mkdir()
    (tmp_path / "resources" / "052_Florestan_Ahh_Choir.sf2").touch()
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    torch.save(build_export_data(checkpoint), tmp_path / "deploy" / "model.pth")
    monkeypatch.setattr(api_main, "project_path", tmp_path)
    with TestClient(api_main.app):
        assert type(api_main.model) is PositionalMusicTransformer
        assert same_output(api_main.model, trained)
