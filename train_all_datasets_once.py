"""Run full training sequentially across all available dataset roots once.

Each dataset run writes models/plots to dedicated subfolders under:
- saved_models/multi_dataset_runs/<dataset_slug>
- outputs/multi_dataset_runs/<dataset_slug>
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import main

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CANDIDATE_DATASETS = [
    "data/asl_archive_dataset",
    "data/asl_archive5_balanced",
    "data/asl_archive5_fast",
    "data/asl_dataset_split",
    "data/asl_letters",
]


def _dataset_slug(path: str) -> str:
    return path.replace("/", "_").replace("\\", "_")


def _is_valid_dataset_root(root: Path) -> tuple[bool, str, int, int]:
    train_dir = root / "train"
    test_dir = root / "test"

    if not train_dir.exists() or not test_dir.exists():
        return False, "missing train/test folder", 0, 0

    train_classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    test_classes = sorted([d.name for d in test_dir.iterdir() if d.is_dir()])

    if not train_classes or not test_classes:
        return False, "empty class directories", 0, 0

    if train_classes != test_classes:
        return False, "train/test class folders mismatch", len(train_classes), len(test_classes)

    return True, "ok", len(train_classes), len(test_classes)


def run_all() -> None:
    started_at = datetime.now(timezone.utc).isoformat()
    summary = {
        "started_at": started_at,
        "runs": [],
    }

    root = Path(".")
    valid_roots = []

    for dataset in CANDIDATE_DATASETS:
        dataset_root = root / dataset
        is_valid, reason, train_class_count, test_class_count = _is_valid_dataset_root(dataset_root)
        summary["runs"].append(
            {
                "dataset": dataset,
                "valid": is_valid,
                "validation_reason": reason,
                "train_class_count": train_class_count,
                "test_class_count": test_class_count,
                "status": "pending" if is_valid else "skipped",
            }
        )
        if is_valid:
            valid_roots.append(dataset)

    for run in summary["runs"]:
        if not run["valid"]:
            logger.warning("Skipping %s (%s)", run["dataset"], run["validation_reason"])

    for dataset in valid_roots:
        slug = _dataset_slug(dataset)
        output_model_dir = f"saved_models/multi_dataset_runs/{slug}"
        output_eval_dir = f"outputs/multi_dataset_runs/{slug}"

        logger.info("=" * 80)
        logger.info("Starting dataset run: %s", dataset)
        logger.info("Model output: %s", output_model_dir)
        logger.info("Eval output: %s", output_eval_dir)
        logger.info("=" * 80)

        # Override configuration for this dataset run.
        main.DATASET_CONFIG["use_synthetic_data"] = False
        main.DATASET_CONFIG["train_dir"] = dataset
        main.DATASET_CONFIG["test_dir"] = dataset
        main.TRAINING_CONFIG["output_dir"] = output_model_dir
        main.EVALUATION_CONFIG["output_dir"] = output_eval_dir

        run_entry = next(item for item in summary["runs"] if item["dataset"] == dataset)
        run_entry["status"] = "running"
        run_entry["started_at"] = datetime.now(timezone.utc).isoformat()

        ok = False
        error_text = None
        try:
            ok = bool(main.train_all_models())
        except Exception as exc:  # pragma: no cover
            error_text = str(exc)
            ok = False

        run_entry["finished_at"] = datetime.now(timezone.utc).isoformat()
        run_entry["status"] = "success" if ok else "failed"
        run_entry["model_output_dir"] = output_model_dir
        run_entry["eval_output_dir"] = output_eval_dir
        if error_text:
            run_entry["error"] = error_text

        logger.info("Dataset %s finished with status=%s", dataset, run_entry["status"])

    summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    summary_path = Path("outputs/multi_dataset_runs/training_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    succeeded = sum(1 for r in summary["runs"] if r["status"] == "success")
    failed = sum(1 for r in summary["runs"] if r["status"] == "failed")
    skipped = sum(1 for r in summary["runs"] if r["status"] == "skipped")
    logger.info("All dataset runs completed. success=%d failed=%d skipped=%d", succeeded, failed, skipped)
    logger.info("Summary written to %s", summary_path)


if __name__ == "__main__":
    run_all()
