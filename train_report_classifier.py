# train_report_classifier.py

import csv
from sklearn.linear_model import LogisticRegression
from joblib import dump
from report_similarity import compute_report_similarities

REPORT_TRAINING_CSV = "report_training_pairs.csv"
REPORT_MODEL_PATH = "report_classifier.joblib"


def load_report_training_data(csv_path: str):
    """
    Load training pairs from CSV and compute similarity features
    for each pair: [tfidf_cosine, ngram_jaccard, embedding_cosine].
    """
    X = []
    y = []

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            file_a = row["file_a"].strip()
            file_b = row["file_b"].strip()
            label = int(row["label"])

            try:
                with open(file_a, "r", encoding="utf-8", errors="ignore") as fa:
                    text_a = fa.read()
                with open(file_b, "r", encoding="utf-8", errors="ignore") as fb:
                    text_b = fb.read()
            except FileNotFoundError as e:
                print(f"Skipping pair with missing file: {e}")
                continue

            tfidf_sim, ngram_jacc, emb_sim = compute_report_similarities(text_a, text_b)
            X.append([tfidf_sim, ngram_jacc, emb_sim])
            y.append(label)

    return X, y


def train_and_save_report_model():
    print(f"Loading training data from {REPORT_TRAINING_CSV} ...")
    X, y = load_report_training_data(REPORT_TRAINING_CSV)
    print(f"Loaded {len(X)} training pairs.")

    if len(X) < 2:
        raise ValueError("Not enough training data. Add more pairs to report_training_pairs.csv.")

    model = LogisticRegression()
    model.fit(X, y)

    dump(model, REPORT_MODEL_PATH)
    print(f"Report model trained and saved to {REPORT_MODEL_PATH}")


if __name__ == "__main__":
    train_and_save_report_model()
