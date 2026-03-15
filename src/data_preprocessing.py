import os
import re
import nltk
import pandas as pd
import contractions  
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from config import (
    RAW_DATA_PATH, PROCESSED_DATA_PATH,
    LABEL_COLUMN, DELIMITER
)

# Download required NLTK resources
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))

def expand_contractions(text: str) -> str:
    """Expand English contractions using the contractions library."""
    return contractions.fix(text)  # Use the library's fix function

def clean_text(text: str) -> str:
    """
    Full preprocessing pipeline:
    1. Lowercase
    2. Expand contractions
    3. Remove URLs
    4. Remove special characters / digits
    5. Tokenize with NLTK
    6. Remove stopwords
    """
    # 1. Lowercase
    text = str(text).lower()

    # 2. Expand contractions
    text = expand_contractions(text)

    # 3. Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # 4. Remove non-alphabetic characters (keep spaces)
    text = re.sub(r"[^a-z\s]", "", text)

    # 5. Tokenize using NLTK
    tokens = word_tokenize(text)

    # 6. Remove stopwords and short tokens
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]

    return " ".join(tokens)

def load_and_preprocess() -> pd.DataFrame:
    print("[1/4] Loading dataset...")
    df = pd.read_csv(RAW_DATA_PATH, delimiter=DELIMITER, on_bad_lines="skip")
    print(f"      Loaded {len(df)} rows | Columns: {list(df.columns)}")

    # Step 1 — Remove irrelevant column (filename)
    if "filename" in df.columns:
        df = df.drop(columns=["filename"])
        print("      Dropped 'filename' column.")

    # Keep only needed columns and drop missing values
    before = len(df)
    df = df[["title", "content", LABEL_COLUMN]].dropna()
    after = len(df)
    if before != after:
        print(f"      Dropped {before - after} rows with missing values.")

    # Step 2 — Combine title and content into one field
    print("[2/4] Combining title and content...")
    df = df.copy()
    df["combined_text"] = df["title"] + " " + df["content"]

    # Step 3–6 — Clean text (lowercase, contractions, special chars, tokenize, stopwords)
    print("[3/4] Cleaning text (contractions → special chars → tokenize → stopwords)...")
    df["cleaned_text"] = df["combined_text"].apply(clean_text)

    # Remove empty rows after cleaning
    df = df[df["cleaned_text"].str.strip() != ""]
    print(f"[4/4] Saving processed data...")

    # Keep only required columns
    df = df[[LABEL_COLUMN, "cleaned_text"]]

    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)

    print(f"      Processed data saved → {PROCESSED_DATA_PATH}")
    print(f"      Categories: {sorted(df[LABEL_COLUMN].unique())}")
    print(f"      Total articles: {len(df)}")

    return df

if __name__ == "__main__":
    load_and_preprocess()
