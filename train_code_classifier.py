import csv
from code_features import extract_code_features_from_path
from code_similarity import compute_code_similarities
from sklearn.linear_model import LogisticRegression
from joblib import dump

TRAINING_CSV = "training_pairs.csv"
MODEL_PATH = "code_classifier.joblib"


def load_training_data(csv_path: str):
    X = []
    y = []

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            file_a = row["file_a"].strip()
            file_b = row["file_b"].strip()
            label = int(row["label"])

            feats_a = extract_code_features_from_path(file_a)
            feats_b = extract_code_features_from_path(file_b)

            cosine, lcs_norm, jacc = compute_code_similarities(feats_a, feats_b)
            X.append([cosine, lcs_norm, jacc])
            y.append(label)

    return X, y


def train_and_save_model():
    print(f"Loading training data from {TRAINING_CSV} ...")
    X, y = load_training_data(TRAINING_CSV)
    print(f"Loaded {len(X)} training pairs.")

    if len(X) < 2:
        raise ValueError("Not enough training data. Add more pairs to training_pairs.csv.")

    model = LogisticRegression()
    model.fit(X, y)

    dump(model, MODEL_PATH)
    print(f"Model trained and saved to {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save_model()
