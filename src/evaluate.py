import os
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from train import load_model
from config import METRICS_PATH


def evaluate_model(X_test, y_test):
    """Load saved model, evaluate on test set, and save metrics to file."""
    print("[4/4] Evaluating model...")

    model, vectorizer = load_model()

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=4)
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

    print(f"\n{'='*50}")
    print(f"  FINAL TEST ACCURACY: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"{'='*50}\n")
    print("Classification Report:")
    print(report)
    print("Confusion Matrix:")
    _print_confusion_matrix(cm, model.classes_)

    _save_metrics(accuracy, report, cm, model.classes_)

    return accuracy


def _print_confusion_matrix(cm, labels):
    """Pretty-print confusion matrix to console."""
    col_width = max(len(str(l)) for l in labels) + 2
    header = " " * col_width + "  ".join(f"{l:>{col_width}}" for l in labels)
    print(header)
    for label, row in zip(labels, cm):
        row_str = f"{label:>{col_width}}" + "  ".join(f"{v:>{col_width}}" for v in row)
        print(row_str)
    print()


def _save_metrics(accuracy, report, cm, labels):
    """Save all metrics to results/metrics.txt."""
    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        f.write("=" * 50 + "\n")
        f.write("  NEWS ARTICLE CLASSIFICATION — RESULTS\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Dataset    : BBC News Dataset\n")
        f.write(f"Model      : Logistic Regression (TF-IDF features)\n\n")
        f.write(f"Test Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)\n\n")
        f.write("Classification Report:\n")
        f.write(report + "\n")
        f.write("Confusion Matrix:\n")
        col_width = max(len(str(l)) for l in labels) + 2
        header = " " * col_width + "  ".join(f"{l:>{col_width}}" for l in labels)
        f.write(header + "\n")
        for label, row in zip(labels, cm):
            row_str = f"{label:>{col_width}}" + "  ".join(f"{v:>{col_width}}" for v in row)
            f.write(row_str + "\n")
    print(f"      Results saved → {METRICS_PATH}")


if __name__ == "__main__":
    from data_preprocessing import load_and_preprocess
    from feature_engineering import build_features

    df = load_and_preprocess()
    X_train, X_test, y_train, y_test, vectorizer = build_features(df)
    evaluate_model(X_test, y_test)
