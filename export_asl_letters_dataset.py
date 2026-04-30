"""
Export the labeled ASL letters dataset from Hugging Face into a local
train/test folder structure that the training pipeline can consume.
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

from datasets import load_dataset
from sklearn.model_selection import train_test_split


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _extract_image(sample):
    image = sample.get("image") or sample.get("img") or sample.get("pixel_values")
    if image is None:
        raise KeyError("Could not find an image field in the dataset sample")
    return image


def _extract_label(sample, label_names):
    label = sample.get("label")
    if label is None:
        label = sample.get("class")
    if label is None:
        label = sample.get("ground_truth")

    if hasattr(label, "item"):
        label = label.item()

    if isinstance(label, int) and label_names:
        return label_names[label]

    return str(label)


def export_dataset(dataset_id, output_root, test_size=0.2, seed=42):
    logger.info("Loading dataset: %s", dataset_id)
    dataset = load_dataset(dataset_id)

    if hasattr(dataset, "keys"):
        split_name = "train" if "train" in dataset else next(iter(dataset.keys()))
        records = dataset[split_name]
    else:
        records = dataset

    label_names = None
    if hasattr(records, "features") and "label" in records.features:
        label_feature = records.features["label"]
        label_names = getattr(label_feature, "names", None)

    sample_labels = [_extract_label(sample, label_names) for sample in records]
    indices = list(range(len(records)))

    train_indices, test_indices = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=sample_labels,
    )

    train_dir = output_root / "train"
    test_dir = output_root / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    def save_subset(subset_indices, split_dir):
        for sample_index in subset_indices:
            sample = records[sample_index]
            image = _extract_image(sample)
            label = _extract_label(sample, label_names)
            label_dir = split_dir / label
            label_dir.mkdir(parents=True, exist_ok=True)

            image_path = label_dir / f"sample_{sample_index}.jpg"
            if hasattr(image, "save"):
                image.save(image_path)
            else:
                raise TypeError(f"Unsupported image object type: {type(image)!r}")

    logger.info("Exporting training split to %s", train_dir)
    save_subset(train_indices, train_dir)
    logger.info("Exporting test split to %s", test_dir)
    save_subset(test_indices, test_dir)

    logger.info(
        "Export complete: %s training samples, %s test samples, %s classes",
        len(train_indices),
        len(test_indices),
        len(set(sample_labels)),
    )


def main():
    parser = argparse.ArgumentParser(description="Export ASL letters dataset")
    parser.add_argument(
        "--dataset-id",
        default="EitanG98/asl_letters",
        help="Hugging Face dataset id to export",
    )
    parser.add_argument(
        "--output-root",
        default="data/asl_letters",
        help="Output directory for train/test folders",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    export_dataset(
        dataset_id=args.dataset_id,
        output_root=Path(args.output_root),
        test_size=args.test_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()