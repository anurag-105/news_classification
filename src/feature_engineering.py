import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from config import PROCESSED_DATA_PATH, LABEL_COLUMN, MAX_FEATURES, NGRAM_RANGE, TEST_SIZE, RANDOM_STATE


def build_features(df: pd.DataFrame = None):
    """
    Load processed data, apply TF-IDF vectorization, and split into train/test sets.
    Returns: X_train, X_test, y_train, y_test, vectorizer
    """
    if df is None:
        print("[2/4] Loading processed data for feature engineering...")
        df = pd.read_csv(PROCESSED_DATA_PATH)
    else:
        print("[2/4] Building features from preprocessed data...")

    X = df["cleaned_text"]
    y = df[LABEL_COLUMN]

    # Train/test split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(
    max_features=None,            # No cap — use full vocabulary
    ngram_range=NGRAM_RANGE,
    sublinear_tf=True,            # Apply log normalization
    min_df=2,                     # Ignore very rare terms
    strip_accents="unicode",      # Normalize accented characters
    )
    X_train = vectorizer.fit_transform(X_train_raw)
    X_test = vectorizer.transform(X_test_raw)

    print(f"      Vocabulary size  : {len(vectorizer.vocabulary_)}")
    print(f"      Training samples : {X_train.shape[0]}")
    print(f"      Test samples     : {X_test.shape[0]}")
    print(f"      Feature matrix   : {X_train.shape[1]} TF-IDF features")

    return X_train, X_test, y_train, y_test, vectorizer


if __name__ == "__main__":
    build_features()