"""
Compare two trained models by ear, without knowing which one is playing.

Each pair starts from the same note, with one chorale from each model in a random order.

    python -m src.blind_test --runs <mlflow_run_id> <mlflow_run_id>
    python -m src.blind_test --check outputs/blind_test/<folder> --choices ABBANABBAB
"""

import argparse
import contextlib
import io
import json
import random
from datetime import datetime
from math import comb
from pathlib import Path

import mlflow
import torch
from mlflow.tracking import MlflowClient

from rendering.midi import sequences_to_midi
from src.compare_runs import load_run_model
from src.evaluate import DATA_PATH, PROJECT_PATH, generate_samples

KEY_NAME = "answer_key.json"


def make_test(models: dict, start_pitches: list[int], length: int, seed: int, folder: Path):
    """Save pairs of MIDI files in folder/listen, and which model made each one in the answer key."""
    samples = {name: generate_samples(model, start_pitches, length, seed) for name, model in models.items()}
    listen = folder / "listen"
    listen.mkdir(parents=True)

    # Generating sets the usual random seed, which would make the order predictable
    order = random.SystemRandom()
    key = []
    for index in range(len(start_pitches)):
        names = order.sample(list(models), 2)
        pitches, starts = zip(*(samples[name][index] for name in names))
        with contextlib.redirect_stdout(io.StringIO()):
            paths = sequences_to_midi([torch.tensor(p) for p in pitches], folder, return_output_paths=True, starts=starts)
        for label, path in zip("AB", paths):
            path.replace(listen / f"pair{index + 1:02}_{label}.mid")
        key.append(dict(zip("AB", names)))
    (folder / "midi").rmdir()
    (folder / KEY_NAME).write_text(json.dumps(key, indent=2))


def count_wins(key: list[dict], choices: str) -> dict[str, int]:
    """Pairs won by each model. N means no preference."""
    choices = choices.upper()
    if len(choices) != len(key) or set(choices) - set("ABN"):
        raise ValueError(f"Give {len(key)} choices, one for each pair: A, B, or N for no preference")
    wins = dict.fromkeys(sorted(key[0].values()), 0)
    for pair, choice in zip(key, choices):
        if choice != "N":
            wins[pair[choice]] += 1
    return wins


def chance_of_luck(wins: dict[str, int]) -> float:
    """How often random guessing would favour either model at least this strongly."""
    total, best = sum(wins.values()), max(wins.values())
    return min(1.0, 2 * sum(comb(total, k) for k in range(best, total + 1)) / 2 ** total)


def main():
    parser = argparse.ArgumentParser(description="Compare two trained models in a blind listening test")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--runs", nargs=2, metavar="RUN_ID", help="MLflow runs to compare")
    action.add_argument("--check", type=Path, metavar="FOLDER", help="Finished test to reveal, together with --choices")
    parser.add_argument("--choices", help="The better one of each pair in order, such as ABBANABBAB")
    parser.add_argument("--mlflow-uri", type=str, default="sqlite:///mlflow.db")
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--length", type=int, default=512, help="Tokens per chorale: 16 for each beat")
    parser.add_argument("--seed", type=int, default=1000, help="Differs from src.evaluate, so these are new chorales")
    args = parser.parse_args()

    if args.check:
        if not args.choices:
            parser.error("--check needs --choices")
        try:
            wins = count_wins(json.loads((args.check / KEY_NAME).read_text()), args.choices)
        except ValueError as error:
            parser.error(str(error))
        for name, number in wins.items():
            print(f"{number:3} preferred   {name}")
        print(f"\nRandom guessing would give a result this one-sided {chance_of_luck(wins):.0%} of the time.")
        return

    if args.runs[0] == args.runs[1]:
        parser.error("--runs needs two different runs")
    if args.pairs < 1 or args.length < 4:
        parser.error("--pairs must be at least 1 and --length at least 4")

    mlflow.set_tracking_uri(args.mlflow_uri)
    client = MlflowClient()
    models = {}
    for run_id in args.runs:
        params = client.get_run(run_id).data.params
        name = f"musical_position={params.get('musical_position')}, vocabulary={params.get('vocabulary', 1)}, seed={params.get('seed')}, run={run_id}"
        models[name] = load_run_model(client, run_id)

    with open(DATA_PATH) as f:
        starts = [piece[0][0] for piece in json.load(f)["train"] if piece[0][0] >= 0]
    start_pitches = random.Random(args.seed).choices(starts, k=args.pairs)
    folder = PROJECT_PATH / "outputs" / "blind_test" / datetime.now().strftime("%Y%m%d_%H%M%S")
    make_test(models, start_pitches, args.length, args.seed, folder)
    print(f"\nListen to the pairs in {folder / 'listen'}")
    print(f"Write down A, B or N (no preference) for each pair before opening {KEY_NAME}")


if __name__ == "__main__":
    main()
