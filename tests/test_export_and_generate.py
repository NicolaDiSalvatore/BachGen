from unittest.mock import MagicMock

import mlflow
import numpy as np
import pytest
import torch

from src import generate
from src.export_model import export_best_model
from src.export_model_direct import export_best_model_direct
from src.models.transformer import MusicTransformer, create_model
from src.utils import EXPERIMENT_NAME


def make_model():
    return MusicTransformer(vocab_size=60, seq_len=48, attention_hidden_dim=16,
                            feedforward_hidden_dim=24, num_decoder_layers=2, num_attention_heads=2)


def save_checkpoint(path, loss):
    """Save a checkpoint like src.train does, including the NumPy random state."""
    model = make_model()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "avg_validation_loss": loss,
        "attention_hidden_size": 16,
        "feedforward_hidden_dim": 24,
        "num_decoder_layers": 2,
        "num_attention_heads": 2,
        "rng_state": {"numpy": np.random.get_state()},
    }, path)
    return model


def assert_exported(path, expected):
    """Rebuild the model from the exported file the way api/main.py does."""
    exported = torch.load(path, weights_only=False)
    config = dict(exported["config"])
    model = create_model(attention_hidden_dim=config.pop("attention_hidden_size"), **config)
    model.load_state_dict(exported["model_state_dict"])
    assert (model.vocab_size, model.seq_len) == (60, 48)
    for name, weights in expected.state_dict().items():
        assert torch.equal(weights, model.state_dict()[name])


def test_direct_export(tmp_path):
    best = save_checkpoint(tmp_path / "runs" / "a" / "checkpoints" / "best_val.pth", 0.2)
    save_checkpoint(tmp_path / "runs" / "b" / "checkpoints" / "best_val.pth", 0.5)

    output = tmp_path / "out" / "model.pth"
    assert export_best_model_direct(str(tmp_path / "runs"), str(output))
    assert_exported(output, best)


@pytest.fixture
def mlflow_uri(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    # Absolute, because MLflow reuses the open database when the address is the same
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    yield uri
    mlflow.set_tracking_uri(previous)


def test_mlflow_export_picks_best_epoch_loss(tmp_path, mlflow_uri):
    mlflow.set_experiment(EXPERIMENT_NAME)
    models = {}
    # "a" has the best checkpoint, even though its last epoch was worse than "b"
    for name, best_loss, last_loss in (("a", 0.2, 0.9), ("b", 0.5, 0.5)):
        path = tmp_path / name / "best_val.pth"
        models[name] = save_checkpoint(path, best_loss)
        with mlflow.start_run():
            mlflow.log_artifact(str(path), "checkpoints")
            mlflow.log_metrics({"val_loss": last_loss, "best_validation_loss": best_loss})

    output = tmp_path / "out" / "model.pth"
    assert export_best_model(output_path=str(output), mlflow_uri=mlflow_uri)
    assert_exported(output, models["a"])


def test_mlflow_export_without_finished_runs(tmp_path, mlflow_uri):
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run():
        mlflow.log_metric("val_loss", 0.5)
    assert not export_best_model(output_path=str(tmp_path / "model.pth"), mlflow_uri=mlflow_uri)


def test_generate_loads_registered_model_and_saves_everything(monkeypatch, tmp_path):
    fake_mlflow = MagicMock()
    fake_mlflow.pytorch.load_model.return_value = make_model()
    monkeypatch.setattr(generate, "mlflow", fake_mlflow)
    monkeypatch.setattr(generate, "MlflowClient", MagicMock())
    monkeypatch.setattr(generate, "__file__", str(tmp_path / "src" / "generate.py"))

    generate.generate_music(2, 16, 1.0, 0, 0.9, 1)

    fake_mlflow.pytorch.load_model.assert_called_once_with("models:/TransformerBachDataset/latest")
    outputs = tmp_path / "outputs"
    assert len(list(outputs.glob("midi/*.mid"))) == 2
    assert len(list(outputs.glob("sequences/*.pt"))) == 2
    assert len(list(outputs.glob("configs/*.json"))) == 1
