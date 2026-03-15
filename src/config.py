import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data paths
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "bbc-news-data.csv")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "processed_data.csv")

# Model path
MODEL_PATH = os.path.join(BASE_DIR, "models", "news_classifier.pkl")

# Results path
METRICS_PATH = os.path.join(BASE_DIR, "results", "metrics.txt")

# Dataset config
TEXT_COLUMN = "content"
LABEL_COLUMN = "category"
DELIMITER = "\t"

# Model config
TEST_SIZE = 0.20
RANDOM_STATE = 42
MAX_FEATURES = 10000
NGRAM_RANGE = (1, 2)
