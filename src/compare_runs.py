"""
Score the music of every finished run in a training sweep, and log the scores to MLflow.

    python -m src.compare_runs --sweep musical_position
"""

import argparse
import json
import tempfile

import mlflow
from mlflow.tracking import MlflowClient

from src.evaluate import DATA_PATH, evaluate_model, load_model
from src.utils import EXPERIMENT_NAME


def finished_runs(sweep: str) -> list:
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT_NAME], filter_string=f"tags.sweep = '{sweep}'", output_format="list")
    return [run for run in runs if "best_validation_loss" in run.data.metrics]


def load_run_model(client: MlflowClient, run_id: str):
    """Load a run's best epoch."""
    with tempfile.TemporaryDirectory() as folder:
        return load_model(client.download_artifacts(run_id, "checkpoints/best_val.pth", folder))


def score_run(client: MlflowClient, run, data: dict, samples: int, length: int) -> float:
    """Score the run's best epoch, unless it already has a score with these settings."""
    settings = f"{samples} samples of {length} tokens"
    if run.data.tags.get("bach_score_settings") == settings:
        return run.data.metrics["bach_score"]

    model = load_run_model(client, run.info.run_id)
    result, _ = evaluate_model(model, data, samples, length, temperature=1.0, top_k=0, top_p=0.9)

    client.log_metric(run.info.run_id, "bach_score", result["overall"])
    for name, rate in result["rates"].items():
        client.log_metric(run.info.run_id, "bach_" + name.replace(" ", "_"), rate)
    if "repeated_notes" in result:
        client.log_metric(run.info.run_id, "repeated_notes", result["repeated_notes"])
    client.set_tag(run.info.run_id, "bach_score_settings", settings)
    return result["overall"]


def main():
    parser = argparse.ArgumentParser(description="Score every finished run in a training sweep")
    parser.add_argument("--sweep", required=True, help="Name of the config file used for training, without .yaml")
    parser.add_argument("--mlflow-uri", type=str, default="sqlite:///mlflow.db")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--length", type=int, default=256)
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.mlflow_uri)
    client = MlflowClient()
    runs = finished_runs(args.sweep)
    if not runs:
        raise SystemExit(f"No finished runs found for sweep '{args.sweep}'")

    with open(DATA_PATH) as f:
        data = json.load(f)
    rows = []
    for number, run in enumerate(runs, start=1):
        print(f"Run {number}/{len(runs)}: {run.info.run_id}")
        rows.append((score_run(client, run, data, args.samples, args.length), run))

    # Show only the settings that differ between runs
    names = sorted({name for run in runs for name in run.data.params})
    differing = [name for name in names if len({run.data.params.get(name) for run in runs}) > 1]
    print("\nBach score (1.0 is best), validation loss, settings")
    for score, run in sorted(rows, key=lambda row: row[0]):
        settings = ", ".join(f"{name}={run.data.params.get(name)}" for name in differing)
        print(f"  {score:5.2f}   {run.data.metrics['best_validation_loss']:.4f}   {settings}   {run.info.run_id}")


if __name__ == "__main__":
    main()
