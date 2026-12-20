import io
import os
import tempfile
import time
import zipfile

import gradio as gr
import pytest
import torch
from fastapi.testclient import TestClient

from api import main as api_main
from src.models.transformer import MusicTransformer


@pytest.fixture
def client(monkeypatch, tmp_path):
    torch.manual_seed(0)
    # Same vocabulary size as the deployed model, otherwise tiny
    model = MusicTransformer(
        vocab_size=60,
        seq_len=64,
        attention_hidden_dim=16,
        feedforward_hidden_dim=16,
        num_decoder_layers=1,
        num_attention_heads=2,
    )
    monkeypatch.setattr(api_main, "model", model.eval())
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    # Not used as a context manager, so the lifespan (model download) doesn't run
    return TestClient(api_main.app)


def generate(client, **params):
    return client.post("/api/generate", json={"sequence_length": 32, **params})


def download_midis(client, response):
    assert response.status_code == 200, response.text
    zipped = client.get(response.json()["download_url"])
    assert zipped.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zipped.content)) as z:
        return [z.read(name) for name in sorted(z.namelist())]


def test_download_url_returns_every_sample(client):
    assert len(download_midis(client, generate(client, n_samples=3))) == 3


@pytest.mark.parametrize("params", [{}, {"seed": None}, {"seed": 0}])
def test_missing_or_zero_seed_is_random(client, params):
    seeds = set()
    for _ in range(2):
        response = generate(client, **params)
        assert response.status_code == 200, response.text
        seeds.add(response.json()["seed"])
    assert len(seeds) == 2
    assert 0 not in seeds


def test_returned_seed_reproduces_the_run(client):
    first = generate(client)
    second = generate(client, seed=first.json()["seed"])
    assert download_midis(client, first) == download_midis(client, second)


def test_seed_too_large_is_rejected(client):
    assert generate(client, seed=2**32).status_code == 422


@pytest.mark.parametrize("pitch, status", [(29, 422), (30, 200), (87, 200), (88, 422)])
def test_start_pitch_range(client, pitch, status):
    assert generate(client, start_pitch=pitch).status_code == status


def test_top_k_larger_than_vocab(client):
    assert generate(client, top_k=100).status_code == 200


def test_download_rejects_wildcards(client):
    assert generate(client).status_code == 200
    assert client.get("/api/download/*").status_code == 404


def test_only_expired_runs_are_removed(client, tmp_path):
    old = tmp_path / f"{api_main.API_RUN_PREFIX}old"
    unrelated = tmp_path / "unrelated"
    expired = time.time() - api_main.RUN_TTL_SECONDS - 60
    for folder in (old, unrelated):
        folder.mkdir()
        os.utime(folder, (expired, expired))

    recent = generate(client)
    assert generate(client).status_code == 200

    assert not old.exists()
    assert unrelated.exists()
    assert client.get(recent.json()["download_url"]).status_code == 200


def test_failed_run_leaves_no_folder(client, monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(api_main, "generate_sequences", fail)
    assert generate(client).status_code == 500
    assert not list(tmp_path.glob(f"{api_main.API_RUN_PREFIX}*"))


def test_web_page_length_limit():
    length_input = api_main.length_input
    assert length_input.preprocess(api_main.MAX_SEQUENCE_LENGTH) == api_main.MAX_SEQUENCE_LENGTH
    for length in (31, api_main.MAX_SEQUENCE_LENGTH + 1):
        with pytest.raises(gr.Error):
            length_input.preprocess(length)
