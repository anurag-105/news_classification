import os
import pickle
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from config import MODEL_PATH, RANDOM_STATE


def train_model(X_train, y_train):
    """
    Train a Linear SVM classifier and save it to disk.
    Wrapped in CalibratedClassifierCV to support predict_proba if needed.
    Returns the trained model.
    """
    print("[3/4] Training Linear SVM model...")

    svm = LinearSVC(
        C=5.0,                   # Regularization strength
        max_iter=2000,
        random_state=RANDOM_STATE,
        dual=False,
    )

    # Wrap with CalibratedClassifierCV so predict_proba() is available
    model = CalibratedClassifierCV(svm, cv=5)
    model.fit(X_train, y_train)

    train_acc = model.score(X_train, y_train)
    print(f"      Training accuracy: {train_acc:.4f} ({train_acc * 100:.2f}%)")

    return model


def save_model(model, vectorizer):
    """Save model + vectorizer as a single pickle file."""
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    bundle = {"model": model, "vectorizer": vectorizer}
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"      Model saved → {MODEL_PATH}")


def load_model():
    """Load the saved model + vectorizer bundle."""
    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)
    return bundle["model"], bundle["vectorizer"]


if __name__ == "__main__":
    from data_preprocessing import load_and_preprocess
    from feature_engineering import build_features

    df = load_and_preprocess()
    X_train, X_test, y_train, y_test, vectorizer = build_features(df)
    model = train_model(X_train, y_train)
    save_model(model, vectorizer)