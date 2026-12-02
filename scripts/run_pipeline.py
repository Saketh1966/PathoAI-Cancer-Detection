"""End-to-end PathoAI pipeline runner: setup -> train -> evaluate -> explain."""

from __future__ import annotations

import argparse

from datasets.cli import cmd_setup
from src.config import PROJECT_ROOT, get_logger
from src.evaluation.evaluate import main as evaluate_main
from src.explainability.explainer import generate_explanations_for_cohort
from src.training.train import train_single_model

logger = get_logger("scripts.run_pipeline")


def run_all(priority: str = "breast-fnac", epochs: int = 5, models: list[str] | None = None) -> None:
    cmd_setup(priority=priority, dry_run=False)
    models = models or ["baseline_cnn", "resnet50", "efficientnet_b0"]
    splits_dir = PROJECT_ROOT / "data" / "splits"
    for split_csv in sorted(splits_dir.glob("*_splits.csv")):
        cohort = split_csv.name.replace("_splits.csv", "")
        for arch in models:
            train_single_model(split_csv, architecture=arch, epochs=epochs)
        generate_explanations_for_cohort(cohort, max_samples=3)
    evaluate_main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run complete PathoAI pipeline")
    parser.add_argument("--priority", default="breast-fnac")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    run_all(priority=args.priority, epochs=args.epochs)
