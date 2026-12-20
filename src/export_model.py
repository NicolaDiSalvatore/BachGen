import argparse
import os

import mlflow
import torch

from src.utils import EXPERIMENT_NAME, build_export_data


def export_best_model(run_id=None, output_path="deploy/model.pth", mlflow_uri="sqlite:///mlflow.db"):
    """
    Exports the best model from MLflow to a standalone file.
    If run_id is None, it tries to find the best run from the experiment.
    """

    mlflow.set_tracking_uri(mlflow_uri)
    experiment_name = EXPERIMENT_NAME
    mlflow.set_experiment(experiment_name)

    if run_id is None:
        print(f"Searching for best model in experiment '{experiment_name}'...")

        runs = mlflow.search_runs(
            experiment_names=[experiment_name],
            order_by=["metrics.best_validation_loss ASC"],
            max_results=1
        )

        if runs.empty or "metrics.best_validation_loss" not in runs or runs["metrics.best_validation_loss"].isna().all():
            print("No completed training runs found in experiment.")
            return False

        best_run = runs.iloc[0]
        run_id = best_run.run_id
        val_loss = best_run["metrics.best_validation_loss"]
        print(f"Found best run: {run_id} with validation loss: {val_loss}")
    else:
        print(f"Using specified run_id: {run_id}")


    artifact_path = "checkpoints/best_val.pth"

    try:

        client = mlflow.tracking.MlflowClient()
        local_path = client.download_artifacts(run_id, artifact_path)
        print(f"Downloaded artifact to: {local_path}")


        os.makedirs(os.path.dirname(output_path), exist_ok=True)


        checkpoint = torch.load(local_path, map_location=torch.device('cpu'), weights_only=False)


        export_data = build_export_data(checkpoint)

        torch.save(export_data, output_path)
        print(f"Successfully exported model to {output_path}")
        return True

    except Exception as e:
        print(f"Error exporting model: {e}")
        return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", type=str, help="Specific MLflow run ID to export")
    parser.add_argument("--mlflow-uri", type=str, default="sqlite:///mlflow.db",
                        help="MLflow tracking URI (default: the one src.train uses)")
    args = parser.parse_args()

    export_best_model(args.run_id, mlflow_uri=args.mlflow_uri)
