# BachGen

Generates four-voice Bach-style chorales with a custom PyTorch MusicTransformer, served by FastAPI and Gradio.

## Commands

Run from the repository root, inside the project's virtual environment.

```bash
python -m pytest tests -q                 # all tests
python -m pytest tests/test_api.py -q     # one file
python -m ruff check .                    # lint, also run by CI
python -m deploy.app                      # API and web page on port 7860
python -m src.train --config src/config/search_space.yaml
python -m src.train --run <mlflow_run_id> # resume an interrupted run
python -m src.evaluate --samples 32       # score the music against real Bach
python -m src.export_model                # OVERWRITES deploy/model.pth, back it up first
```

Run the tests and lint before every commit. A bug fix needs a test that fails without it.

## Layout

- `api/main.py`: API endpoints and the Gradio page
- `src/generate.py`: sampling; `rendering/midi.py`: tokens to MIDI
- `src/train.py`: training and config sweep, logged to MLflow (`sqlite:///mlflow.db`)
- `src/models/transformer.py`, `src/layers/`: the model, with relative attention
- `src/data/`: dataset, vocabulary and batching
- `scripts/download_chorales.py`, then `python -m scripts.build_dataset`: make `data/external/chorales.json`, described in `data/DATASET.md`. Never commit the music in `data/external/`

## Things that are easy to break

- **Tokens** come in two versions, explained in `src/data/vocab.py`, and each model says which one it uses (`model.vocabulary`). Version 1, used by the deployed model: 0 is padding, 1 is a rest, pitches start at 2. Each 16th-note step is 4 tokens in the order soprano, alto, tenor, bass, so useful lengths are multiples of 4. Version 2 starts with a token for the metre and upbeat, and has tokens for held notes and the end.
- **The deployed model is a pickled object.** `deploy/model.pth` needs the current module paths, class names and parameter names. It also skips `__init__`, so attributes added there won't exist on it: give them a fallback. Test model changes against this file.
- **Sizes come from the model.** The deployed one has a vocabulary of 60 and a maximum of 2,560 tokens. Read them from the model or its weights, don't hardcode them.
- **Start pitch:** the valid range depends on the model (30-87 now). Use `get_start_pitch_range`.
- **Validation loss** is plain cross-entropy without padding or label smoothing. Runs from before December 2026 used another scale, so don't compare them.
- **Resuming must match an uninterrupted run**, including random state. A test checks this.
- Generation reprocesses the whole sequence for every token, so it gets slow quickly. Keep test lengths around 32.

## Branches and deployment

- `main` is the full project. `deploy` holds only the app files and is what the Hugging Face Space runs. Their histories have diverged: **never merge one into the other**.
- To change the app, make the same edit on both branches, using a temporary `git worktree` for `deploy`. Keep the README on `deploy`: its header configures the Space.
- `deploy` is also a folder, so write `refs/heads/deploy` where Git finds the name ambiguous.
- `deploy` has no tests or CI. Run `tests/test_api.py` from `main` against it before committing.
- **Only push when asked.** `git push hf deploy:main` updates the live site immediately.
- After deploying, wait for the Space to run the new commit, then try a short generation on it.
- CI and the Space use Python 3.14.3 with the versions in `requirements.txt`. A local environment may differ.

## Skills

Start with `bach-generation` for anything about musical quality, data or other Bach genres. The other skills in `.claude/skills/` come from elsewhere and are general. Where they disagree with this file, follow this file:

- Test locally before deploying, and deploy with Git, not `hf upload`.
- Don't move the Space to ZeroGPU or other hardware unless asked.
- Ask before anything that costs money, such as Hugging Face Jobs, and before uploading data or session logs.
- Don't run unattended experiment loops that commit or `git reset --hard`. Log experiments in MLflow.
- `ml-training-recipes` is mostly about large language models. Treat its settings as ideas to test on this small dataset.
