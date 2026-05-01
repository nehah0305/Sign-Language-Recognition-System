"""
Post-training analysis for archive5_long models.
Computes per-class metrics, top confusions, and writes a compact JSON report.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from config import DATASET_CONFIG
from dataset_loader import DatasetLoader
from feature_extraction import FeatureExtractor
from models.cnn_model import CNNModel
from models.rf_model import RFModel
from models.svm_model import KNNModel, SVMModel
from models.transfer_learning_cnn import TransferLearningCNNModel
from preprocessing import Preprocessor


def _as_float_list(arr: np.ndarray) -> list[float]:
    return [float(x) for x in arr.tolist()]


def _top_confusions(cm: np.ndarray, class_names: list[str], top_k: int = 10) -> list[dict]:
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i == j:
                continue
            count = int(cm[i, j])
            if count > 0:
                pairs.append(
                    {
                        "true": class_names[i],
                        "pred": class_names[j],
                        "count": count,
                    }
                )
    pairs.sort(key=lambda x: x["count"], reverse=True)
    return pairs[:top_k]


def _summarize_model(name: str, y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    p, r, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))

    per_class = []
    for idx, cls in enumerate(class_names):
        per_class.append(
            {
                "class": cls,
                "precision": float(p[idx]),
                "recall": float(r[idx]),
                "f1": float(f1[idx]),
                "support": int(support[idx]),
            }
        )

    sorted_by_f1 = sorted(per_class, key=lambda x: x["f1"], reverse=True)

    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "macro_f1": float(np.mean(f1)),
        "top5_classes_by_f1": sorted_by_f1[:5],
        "bottom5_classes_by_f1": sorted_by_f1[-5:],
        "top10_confusions": _top_confusions(cm, class_names, top_k=10),
        "per_class": per_class,
    }


def main() -> None:
    model_dir = Path("saved_models/archive5_long")
    out_dir = Path("outputs/archive5_long")
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = DatasetLoader(data_dir=DATASET_CONFIG["data_dir"], img_size=DATASET_CONFIG["img_size"])
    _x_train, _y_train, x_test, y_test, class_names = loader.load_dataset_from_directory(
        DATASET_CONFIG["train_dir"],
        DATASET_CONFIG["test_dir"],
    )

    pre = Preprocessor(img_size=DATASET_CONFIG["img_size"])
    x_test_cnn = pre.normalize(x_test)

    _tmp_train_ml, x_test_ml = pre.preprocess_for_traditional_ml(x_test, x_test)
    extractor = FeatureExtractor(img_size=DATASET_CONFIG["img_size"])
    x_test_hog = extractor.extract_hog_features(x_test_ml)

    summaries = []

    cnn = CNNModel(input_shape=(DATASET_CONFIG["img_size"], DATASET_CONFIG["img_size"], 3), num_classes=len(class_names))
    cnn.load_model(str(model_dir / "cnn_model.h5"))
    y_pred_cnn = cnn.predict(x_test_cnn)
    summaries.append(_summarize_model("CNN", y_test, y_pred_cnn, class_names))

    tl = TransferLearningCNNModel(
        input_shape=(DATASET_CONFIG["img_size"], DATASET_CONFIG["img_size"], 3),
        num_classes=len(class_names),
    )
    tl.load_model(str(model_dir / "transfer_learning_cnn_model.h5"))
    y_pred_tl = tl.predict(x_test_cnn)
    summaries.append(_summarize_model("Transfer Learning CNN", y_test, y_pred_tl, class_names))

    rf = RFModel(num_classes=len(class_names))
    rf.load_model(str(model_dir / "random_forest_model.pkl"))
    y_pred_rf = rf.predict(x_test_hog)
    summaries.append(_summarize_model("Random Forest", y_test, y_pred_rf, class_names))

    svm = SVMModel(num_classes=len(class_names))
    svm.load_model(str(model_dir / "svm_model.pkl"))
    y_pred_svm = svm.predict(x_test_hog)
    summaries.append(_summarize_model("SVM", y_test, y_pred_svm, class_names))

    knn = KNNModel(num_classes=len(class_names))
    knn.load_model(str(model_dir / "knn_model.pkl"))
    y_pred_knn = knn.predict(x_test_hog)
    summaries.append(_summarize_model("KNN", y_test, y_pred_knn, class_names))

    report = {
        "class_names": class_names,
        "test_size": int(len(y_test)),
        "models": summaries,
    }

    out_json = out_dir / "per_class_summary.json"
    out_txt = out_dir / "per_class_summary.txt"

    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = []
    for m in summaries:
        lines.append(f"Model: {m['model']}")
        lines.append(
            f"  Accuracy={m['accuracy']:.4f} Macro(P/R/F1)=({m['macro_precision']:.4f}, {m['macro_recall']:.4f}, {m['macro_f1']:.4f})"
        )
        lines.append("  Top 5 classes by F1:")
        for row in m["top5_classes_by_f1"]:
            lines.append(
                f"    {row['class']}: F1={row['f1']:.4f} P={row['precision']:.4f} R={row['recall']:.4f}"
            )
        lines.append("  Bottom 5 classes by F1:")
        for row in m["bottom5_classes_by_f1"]:
            lines.append(
                f"    {row['class']}: F1={row['f1']:.4f} P={row['precision']:.4f} R={row['recall']:.4f}"
            )
        lines.append("  Top confusions:")
        for c in m["top10_confusions"][:5]:
            lines.append(f"    true={c['true']} -> pred={c['pred']} (count={c['count']})")
        lines.append("")

    out_txt.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote: {out_json}")
    print(f"Wrote: {out_txt}")
    for m in summaries:
        print(
            f"{m['model']}: acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
