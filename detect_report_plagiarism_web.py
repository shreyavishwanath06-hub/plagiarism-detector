# detect_report_plagiarism_web.py

import os
from typing import List, Dict
from joblib import load

from report_similarity import compute_report_similarities
from report_web_search import search_web_candidates

REPORT_MODEL_PATH = "report_classifier.joblib"

# Fallback weights if model is missing
W_TFIDF = 0.4
W_NGRAM = 0.3
W_EMB = 0.3


def classify_report_label(score: float) -> str:
    """
    Calibrated thresholds for WEB mode based on current model outputs.
    Adjust if you retrain the model or see different ranges.
    """
    if score >= 0.26:
        return "PLAGIARISED"
    elif score >= 0.23:
        return "LIKELY PLAGIARISED"
    else:
        return "NOT PLAGIARISED"



def fallback_score(tfidf_sim: float, ngram_jacc: float, emb_sim: float) -> float:
    """
    Simple weighted combination of similarities used
    only if the trained model is not available.
    """
    return W_TFIDF * tfidf_sim + W_NGRAM * ngram_jacc + W_EMB * emb_sim


def detect_report_plagiarism_web(student_path: str) -> List[Dict]:
    """
    1) Read the student report.
    2) Use Google-based 'search_web_candidates' to get likely web sources.
    3) For each candidate, compute similarities and a plagiarism score.
    4) Return candidates sorted by highest plagiarism score.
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

    # -------- GOOGLE SEARCH STEP -------- #
    candidates = search_web_candidates(student_text, max_results=10)
    if not candidates:
        print("No web candidates found from Google search.")
        return []

    results: List[Dict] = []

    for cand in candidates:
        source_id = cand["id"]       # URL
        source_text = cand["text"]   # title + snippet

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
                "source_id": source_id,             # URL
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
    # Let the user choose which student report to analyze (same as local mode)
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

    choice = input("Enter the number of the report to analyze via WEB search: ").strip()
    try:
        choice_idx = int(choice) - 1
        student_file = files[choice_idx]
    except (ValueError, IndexError):
        print("Invalid choice.")
        exit(1)

    student_path = os.path.join(submissions_folder, student_file)

    matches = detect_report_plagiarism_web(student_path)

    print(f"\nWEB plagiarism results for report: {student_path}\n")
    for r in matches:
        print(
            f"{r['source_id']}: {r['label']} "
            f"(score={r['final_score']:.3f}, "
            f"tfidf={r['tfidf_sim']:.3f}, "
            f"ngram={r['ngram_jacc']:.3f}, "
            f"embedding={r['embedding_sim']:.3f})"
        )
