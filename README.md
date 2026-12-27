# BachGen

[![BachGen CI](https://github.com/NicolaDiSalvatore/BachGen/actions/workflows/ci.yml/badge.svg)](https://github.com/NicolaDiSalvatore/BachGen/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![HuggingFace Space](https://img.shields.io/badge/🤗%20Space-live%20demo-yellow)](https://huggingface.co/spaces/NicolaDiSalvatore/BachGen)

**BachGen** tackles a hard problem in music generation: writing four voices that each work as a melody and still form good harmony together, learned only from a few hundred Bach chorales.

- **New chorales:** four-voice music in the style of Bach, from a MusicTransformer built from scratch
- **MIDI and audio:** download MIDI to edit, or listen to a WAV version (needs Fluidsynth)
- **Web page:** generate and play chorales in the browser with Gradio
- **Controls:** choose the length, starting pitch, tempo and how adventurous the sampling is
- **API:** generate and download chorales from your own code with FastAPI
- **Quality score:** compare the results with real Bach on eleven musical features, and check for copied passages

> **Try it now →** [huggingface.co/spaces/NicolaDiSalvatore/BachGen](https://huggingface.co/spaces/NicolaDiSalvatore/BachGen)

![BachGen UI](assets/screenshot.png)


[▶ Listen to a sample](assets/sample.wav)
---

## Architecture

BachGen uses a **MusicTransformer** built from scratch:

- 4-voice SATB input encoded as flat pitch token sequences
- Causal masking for autoregressive generation
- Pitch augmentation during training for transposition robustness
- Nucleus (top-p) and top-k sampling at inference

---

## Prerequisites

- Python 3.10
- [Fluidsynth](https://www.fluidsynth.org/) (for WAV audio synthesis (optional, MIDI always works))
---

## Quick Start

### Local deployment

```bash
pip install -r requirements.txt
python download_files.py
python -m uvicorn deploy.app:app --host 0.0.0.0 --port 7860
```

### Docker

```bash
docker build -t bachgen .
docker run -p 7860:7860 bachgen
```

### Training

```bash
# fresh run
python -m src.train --config src/config/search_space.yaml --mlflow-uri sqlite:///mlflow.db

# resume from checkpoint
python -m src.train --run <mlflow_run_id>
```

---

## API

### Generate

**Linux / macOS:**
```bash
run_id=$(curl -s -X POST "http://localhost:7860/api/generate" \
  -H "Content-Type: application/json" \
  -d '{"n_samples":1,"sequence_length":256,"temperature":1.0,"top_k":0,"top_p":0.9,"start_pitch":60,"seed":0}' \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['run_id'])")

curl -O "http://localhost:7860/api/download/$run_id"
```

**Windows (PowerShell):**
```powershell
$response = Invoke-WebRequest -Uri "http://localhost:7860/api/generate" `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"n_samples":1,"sequence_length":256,"temperature":1.0,"top_k":0,"top_p":0.9,"start_pitch":60,"seed":0}'

$run_id = ($response.Content | ConvertFrom-Json).run_id
Invoke-WebRequest -Uri "http://localhost:7860/api/download/$run_id" -OutFile "bachgen_output.zip"
```

### Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `n_samples` | Number of sequences to generate | `1` |
| `sequence_length` | Length of generated sequence (tokens) | `256` |
| `temperature` | Sampling temperature — higher = more creative | `1.0` |
| `top_k` | Top-k sampling (`0` to disable) | `0` |
| `top_p` | Nucleus sampling probability | `0.9` |
| `start_pitch` | Starting MIDI pitch (60 = middle C) | `60` |
| `seed` | Random seed (`0` = random) | `0` |

---

## Data

The current model was trained on the [JSB Chorales dataset](https://github.com/czhuang/JSB-Chorales-dataset), which is included in `data/`. Its source doesn't state a license.

Work has started on using the [370 chorales edited by Craig Stuart Sapp](https://github.com/craigsapp/bach-370-chorales), because they tell repeated notes apart from held ones. They aren't included here, because they are for non-commercial use only. To download them:

```bash
python scripts/download_chorales.py
```

---

## Measuring quality

```bash
python -m src.evaluate --samples 32
```

Generates chorales and compares them with Bach's on eleven musical features, such as parallel fifths, chords, melodic intervals and rhythm. A score of 1.0 means they are as close to Bach as other real chorales; higher is worse. It also checks for passages copied from the training chorales. The report and MIDI files are saved in `outputs/evaluation/`.

Compare models using the same number of samples and the same length. The score can't judge everything, so listen to the results too.

To compare every finished run of a training sweep:

```bash
python -m src.train --config src/config/musical_position.yaml
python -m src.compare_runs --sweep musical_position
```

---

## Testing

```bash
pytest tests/ -v
```

---

## References

- Huang et al. (2018) — [Music Transformer](https://arxiv.org/abs/1809.04281)
- Bach chorales dataset — [JSB Chorales](http://www-etud.iro.umontreal.ca/~boulanni/icml2012)

Full BibTeX citations in [`references.bib`](./references.bib).

---

## License

- **Code:** MIT — see [LICENSE](LICENSE).
- **Sapp's chorales:** Copyright (C) 2009 Craig Stuart Sapp, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The MIT license doesn't cover them.
- **Models trained on Sapp's chorales:** will be released under CC BY-NC-SA 4.0. The currently published model doesn't use them.
