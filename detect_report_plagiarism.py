# detect_report_plagiarism.py

import os
from typing import List, Dict
from joblib import load

from report_similarity import compute_report_similarities

REPORT_SOURCES_FOLDER = "./report_sources"
REPORT_MODEL_PATH = "report_classifier.joblib"

# Fallback weights if model is missing
W_TFIDF = 0.4
W_NGRAM = 0.3
W_EMB = 0.3


def classify_report_label(score: float) -> str:
    """
    Thresholds for report plagiarism.
    You can tune these later after seeing real scores.
    For now use generic 0.85 / 0.60 boundaries.
    """
    if score >= 0.85:
        return "PLAGIARISED"
    elif score >= 0.60:
        return "LIKELY PLAGIARISED"
    else:
        return "NOT PLAGIARISED"


def fallback_score(tfidf_sim: float, ngram_jacc: float, emb_sim: float) -> float:
    """
    Simple weighted combination of similarities used
    only if the trained model is not available.
    """
    return W_TFIDF * tfidf_sim + W_NGRAM * ngram_jacc + W_EMB * emb_sim


def detect_report_plagiarism_for_student(student_path: str) -> List[Dict]:
    """
    Compare a student report (full text) against all files in REPORT_SOURCES_FOLDER.
    Returns a sorted list of dicts with similarity features and labels.
    """
    if not os.path.exists(student_path):
        raise FileNotFoundError(f"Student report '{student_path}' not found.")

    with open(student_path, "r", encoding="utf-8", errors="ignore") as f:
        student_text = f.read()

    # Try loading trained model
    model = None
    if os.path.exists(REPORT_MODEL_PATH):
        print(f"Loading report classifier from {REPORT_MODEL_PATH} ...")
        model = load(REPORT_MODEL_PATH)
    else:
        print(
            f"No trained report model found at {REPORT_MODEL_PATH}. "
            "Using fallback weighted score."
        )

    results: List[Dict] = []

    if not os.path.isdir(REPORT_SOURCES_FOLDER):
        print(f"Source folder '{REPORT_SOURCES_FOLDER}' does not exist.")
        return results

    for fname in os.listdir(REPORT_SOURCES_FOLDER):
        source_path = os.path.join(REPORT_SOURCES_FOLDER, fname)
        if not os.path.isfile(source_path):
            continue

        with open(source_path, "r", encoding="utf-8", errors="ignore") as f:
            source_text = f.read()

        tfidf_sim, ngram_jacc, emb_sim = compute_report_similarities(
            student_text, source_text
        )

        if model is not None:
            prob = model.predict_proba([[tfidf_sim, ngram_jacc, emb_sim]])[0][1]
            final_score = float(prob)
        else:
            final_score = fallback_score(tfidf_sim, ngram_jacc, emb_sim)

        label = classify_report_label(final_score)

        results.append(
            {
                "source_file": fname,
                "tfidf_sim": tfidf_sim,
                "ngram_jacc": ngram_jacc,
                "embedding_sim": emb_sim,
                "final_score": final_score,
                "label": label,
            }
        )

    # Sort by highest plagiarism score
    results.sort(key=lambda r: r["final_score"], reverse=True)
    return results


if __name__ == "__main__":
    # Let the user choose which student report to analyze
    submissions_folder = "report_submissions"

    if not os.path.isdir(submissions_folder):
        print(f"No 'report_submissions' folder found.")
        exit(0)

    files = [
        f for f in os.listdir(submissions_folder)
        if os.path.isfile(os.path.join(submissions_folder, f))
    ]

    if not files:
        print(f"No student reports found in '{submissions_folder}'.")
        exit(0)

    print("Available student reports:")
    for idx, fname in enumerate(files, start=1):
        print(f"{idx}. {fname}")

    choice = input("Enter the number of the report to analyze: ").strip()
    try:
        choice_idx = int(choice) - 1
        student_file = files[choice_idx]
    except (ValueError, IndexError):
        print("Invalid choice.")
        exit(1)

    student_path = os.path.join(submissions_folder, student_file)

    matches = detect_report_plagiarism_for_student(student_path)

    print(f"\nPlagiarism results for report: {student_path}\n")
    for r in matches:
        print(
            f"{r['source_file']}: {r['label']} "
            f"(score={r['final_score']:.3f}, "
            f"tfidf={r['tfidf_sim']:.3f}, "
            f"ngram={r['ngram_jacc']:.3f}, "
            f"embedding={r['embedding_sim']:.3f})"
        )
