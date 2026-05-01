from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

from dataset_loader import DatasetLoader
from models.transfer_learning_cnn import TransferLearningCNNModel


def main():
    base_dir = Path(__file__).resolve().parent
    test_dir = base_dir / "data" / "asl_archive_dataset" / "test"
    model_path = base_dir / "saved_models" / "transfer_learning_cnn_model.h5"
    output_dir = base_dir / "outputs"
    output_dir.mkdir(exist_ok=True)

    loader = DatasetLoader(img_size=64)
    class_names = sorted([child.name for child in (base_dir / "data" / "asl_archive_dataset" / "train").iterdir() if child.is_dir()])
    X_test, y_test, _ = loader._load_images_from_dir(test_dir, class_names)

    X_test = X_test.astype("float32") / 255.0

    model = TransferLearningCNNModel(input_shape=(64, 64, 3), num_classes=len(class_names))
    model.load_model(model_path)

    y_prob = model.predict_proba(X_test)
    y_pred = np.argmax(y_prob, axis=1)

    cm = confusion_matrix(y_test, y_pred, labels=range(len(class_names)))
    accuracy = accuracy_score(y_test, y_pred)

    np.savetxt(output_dir / "confusion_matrix_transfer_learning_cnn.csv", cm, fmt="%d", delimiter=",")

    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix - Transfer Learning CNN")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    plt.colorbar(image, ax=ax, label="Count")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix_transfer_learning_cnn.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Accuracy: {accuracy:.4f}")
    print("Class names:", class_names)
    print("Confusion matrix:")
    for row in cm.tolist():
        print(row)


if __name__ == "__main__":
    main()