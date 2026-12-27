import random
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import yaml
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader, Dataset

from src import train
from src.data.dataloader import collate_fn

VOCAB_SIZE = 12
MAX_SEQ_LEN = 32


class Chorales(Dataset):
    """Sequences of different lengths, randomly shifted like the real augmentation."""

    def __init__(self, augment):
        generator = torch.Generator().manual_seed(1)
        self.items = [torch.randint(2, 9, (steps, 4), generator=generator) for steps in (2, 8, 3, 6)]
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        shift = random.randint(0, 3) if self.augment else 0
        return self.items[index] + shift, len(self.items[index])


def make_config(**changes):
    values = dict(attention_hidden_size=16, feedforward_hidden_size=16, num_decoder_layers=1,
                  num_attention_heads=2, epochs=3, seed=0, learning_rate=0.01, batch_size=2,
                  accumulation_steps=1, embed_dropout=0.1, ffn_dropout=0.1, attn_dropout=0.1,
                  attn_proj_dropout=0.1, weight_decay=0.01)
    return train.Config(**{**values, **changes})


def run_training(folder, epochs=3, resume=False):
    train.set_seed(0)
    return train.train_and_validate(
        make_config(epochs=epochs), folder, CrossEntropyLoss(ignore_index=0, label_smoothing=0.1),
        DataLoader(Chorales(True), batch_size=2, shuffle=True, collate_fn=collate_fn),
        DataLoader(Chorales(False), batch_size=2, collate_fn=collate_fn),
        VOCAB_SIZE, MAX_SEQ_LEN, "run", folder / "run" if resume else None, 1)


def load(folder, name):
    return torch.load(folder / "run" / "checkpoints" / name, weights_only=False)


def same_weights(first, second):
    return all(torch.allclose(first[key], second[key]) for key in first)


@pytest.fixture(autouse=True)
def no_mlflow(monkeypatch):
    mlflow = MagicMock()
    monkeypatch.setattr(train, "mlflow", mlflow)
    return mlflow


def script_losses(monkeypatch, losses):
    losses = iter(losses)
    monkeypatch.setattr(train, "evaluate_model", lambda *args: next(losses))


def test_returns_best_epoch_not_last(monkeypatch, tmp_path):
    script_losses(monkeypatch, [1.0, 0.5, 0.9])
    model, loss, epoch = run_training(tmp_path)

    assert (loss, epoch) == (0.5, 2)
    assert same_weights(model.state_dict(), load(tmp_path, "best_val.pth")["model_state_dict"])
    assert not same_weights(model.state_dict(), load(tmp_path, "last.pth")["model_state_dict"])


def test_early_stopping_count_is_saved_up_to_date(monkeypatch, tmp_path):
    script_losses(monkeypatch, [0.5, 0.8, 0.9])
    run_training(tmp_path)
    assert load(tmp_path, "last.pth")["early_stopping_counter"] == 2


def test_resumed_run_matches_uninterrupted_run(tmp_path):
    full, interrupted = tmp_path / "full", tmp_path / "interrupted"
    run_training(full, epochs=4)
    run_training(interrupted, epochs=2)
    run_training(interrupted, epochs=4, resume=True)

    expected, actual = load(full, "last.pth"), load(interrupted, "last.pth")
    assert actual["epoch"] == expected["epoch"] == 4
    assert same_weights(actual["model_state_dict"], expected["model_state_dict"])


def test_resuming_old_checkpoint_recomputes_best_loss(tmp_path):
    _, expected, _ = run_training(tmp_path, epochs=2)
    for name in ("last.pth", "best_val.pth"):
        checkpoint = load(tmp_path, name)
        checkpoint.pop("validation_metric", None)
        checkpoint["avg_validation_loss"] = 0.001
        checkpoint["early_stopping_best_loss"] = 0.001
        torch.save(checkpoint, tmp_path / "run" / "checkpoints" / name)

    _, loss, _ = run_training(tmp_path, epochs=2, resume=True)
    assert loss == pytest.approx(expected)


def test_validation_loss_ignores_padding_and_smoothing(tmp_path):
    model, loss, _ = run_training(tmp_path, epochs=1)

    total, tokens = 0.0, 0
    with torch.no_grad():
        for sequence, _ in Chorales(False):
            flat = sequence.reshape(1, -1)
            logits = model.eval()(flat[:, :-1])[0]
            total += torch.nn.functional.cross_entropy(logits, flat[0, 1:], reduction="sum").item()
            tokens += flat.shape[1] - 1
    assert loss == pytest.approx(total / tokens, rel=1e-4)


@pytest.fixture
def run_main(monkeypatch, tmp_path, no_mlflow):
    """Run main() on three configs (learning rates 1, 2, 3) with validation losses 0.5, 0.2, 0.9."""
    space = {name: [value] for name, value in vars(make_config()).items()}
    space["learning_rate"] = [1, 2, 3]
    config_path = tmp_path / "space.yaml"
    config_path.write_text(yaml.dump({"search_space": space}))
    losses = {1: 0.5, 2: 0.2, 3: 0.9}
    calls = []

    def fake_training(config, *args):
        run_path = args[7]
        calls.append((config.learning_rate, run_path.name if run_path else None))
        return f"model{config.learning_rate}", losses[config.learning_rate], 1

    run_ids = iter(["run_a", "run_b", "run_c", "final"])
    dataset = MagicMock()
    dataset.return_value.get_min_pitch.return_value = 40
    dataset.return_value.get_max_pitch.return_value = 80
    dataset.return_value.get_max_seq_len.return_value = 32

    def start_run(run_id=None):
        run = MagicMock()
        run.__enter__.return_value = SimpleNamespace(info=SimpleNamespace(run_id=run_id or next(run_ids)))
        run.__exit__.return_value = False
        return run

    no_mlflow.start_run.side_effect = start_run
    no_mlflow.get_run.return_value.data.tags = {"config_id": "1"}
    monkeypatch.setattr(train, "BachDataset", dataset)
    monkeypatch.setattr(train, "DataLoader", MagicMock())
    monkeypatch.setattr(train, "MlflowClient", MagicMock())
    monkeypatch.setattr(train, "train_and_validate", fake_training)
    monkeypatch.setattr(train, "evaluate_model", lambda *args: 0.1)
    monkeypatch.setattr(train, "download_checkpoints_for_resume", lambda *args: True)
    # main() creates its experiments folder next to the source code
    monkeypatch.setattr(train, "__file__", str(tmp_path / "src" / "train.py"))

    def run(*args):
        monkeypatch.setattr("sys.argv", ["train.py", "--config", str(config_path), *args])
        train.main()
        return calls

    return run


def test_best_config_wins_not_last(run_main, no_mlflow):
    run_main()
    registered = [call for call in no_mlflow.pytorch.log_model.call_args_list
                  if "registered_model_name" in call.kwargs]
    assert [call.args[0] for call in registered] == ["model2"]
    no_mlflow.set_tag.assert_any_call("run_id_of_best_overall_model", "run_b")


def test_starting_config_skips_earlier_ones(run_main):
    assert run_main("--starting_config", "1") == [(2, None), (3, None)]


def test_starting_config_out_of_range(run_main):
    with pytest.raises(ValueError, match="doesn't exist"):
        run_main("--starting_config", "3")


def test_only_first_config_resumes(run_main):
    assert run_main("--run", "old_run") == [(2, "old_run"), (3, None)]


def test_best_model_is_tested_with_its_own_vocabulary(run_main, monkeypatch, tmp_path):
    # Both runs get the same loss, so the first one wins, but the last one uses other data
    space = {name: [value] for name, value in vars(make_config(learning_rate=2, dataset="chorales")).items()}
    config_path = tmp_path / "vocabularies.yaml"
    config_path.write_text(yaml.dump({"search_space": {**space, "vocabulary": [1, 2]}}, sort_keys=False))
    monkeypatch.setattr(train, "load_datasets", lambda dataset, vocabulary: (*[MagicMock(**{"get_max_seq_len.return_value": 32})] * 3, 60 * vocabulary))
    tested = []
    monkeypatch.setattr(train, "evaluate_model", lambda *args: tested.append(args[-1]) or 0.1)

    assert len(run_main("--config", str(config_path))) == 2
    assert tested == [60]


def test_unknown_data_is_refused():
    with pytest.raises(ValueError, match="can't be used"):
        train.load_datasets("original", 2)
