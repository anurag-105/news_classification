# News Article Classification using Linear SVM

## Project Overview

This project builds a machine learning pipeline to classify news articles into categories using the BBC News dataset. The system preprocesses text data, converts it into numerical features using TF-IDF, and trains a Linear Support Vector Machine (SVM) model to predict the category of a news article.

## Dataset Source

Dataset used: **BBC News Dataset**(https://www.kaggle.com/datasets/hgultekin/bbcnewsarchive)

Categories in the dataset:

* Business
* Entertainment
* Politics
* Sport
* Technology

Each article contains:

* title
* content
* category

## Folder Structure

```
news_classification_project/
│
├── data/
│   ├── raw/
│   │   └── bbc-news-data.csv
│   └── processed/
│       └── processed_data.csv
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   └── config.py
│
├── models/
│   └── news_classifier.pkl
│
├── results/
│   └── metrics.txt
│
├── requirements.txt
├── README.md
└── main.py
```

## Data Preprocessing

The following preprocessing steps are applied:

* Removed unnecessary column (`filename`)
* Combined title and content
* Converted text to lowercase
* Expanded contractions (e.g., don't → do not)
* Removed URLs
* Removed special characters and digits
* Tokenized text using NLTK
* Removed stopwords

The cleaned text is stored in the **cleaned_text** column.

## Feature Engineering

Text data is converted into numerical features using **TF-IDF (Term Frequency–Inverse Document Frequency)**.

## Model Used

The model used for classification is **Linear Support Vector Machine (Linear SVM)**.

Linear SVM works well for high-dimensional text data and finds an optimal hyperplane to separate news categories.

## Model Evaluation

The trained model is evaluated using:

* Accuracy
* Confusion Matrix

Results are saved in:

```
results/metrics.txt
```

## Final Result

Model: Linear SVM
Accuracy Achieved: **~99%**

The confusion matrix shows that most articles are correctly classified into their respective categories.

## Steps to Run the Project

Clone the repository:

```
git clone <your-repository-link>
cd news_classification_project
```

Install dependencies:

```
pip install -r requirements.txt
```

Run the full pipeline:

```
python main.py
```

Running `main.py` will execute:

1. Data preprocessing
2. Feature engineering
3. Model training
4. Model evaluation

Finally, the accuracy and evaluation results will be printed in the terminal.

## Author
Anurag Thakre

