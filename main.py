import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from data_preprocessing import load_and_preprocess
from feature_engineering import build_features
from train import train_model, save_model
from evaluate import evaluate_model

def main():
    print("  NEWS ARTICLE CLASSIFICATION PIPELINE")
    # Step 1: Preprocessing
    df = load_and_preprocess()
    # Step 2: Feature Engineering
    X_train, X_test, y_train, y_test, vectorizer = build_features(df)
    # Step 3: Training
    model = train_model(X_train, y_train)
    save_model(model, vectorizer)
    # Step 4: Evaluation
    accuracy = evaluate_model(X_test, y_test)
    print("\n" + "=" * 50)
    print(f"  PIPELINE COMPLETE")
    print(f"  Final Test Accuracy: {accuracy * 100:.2f}%")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
