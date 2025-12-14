# detect_code_plagiarism.py

import os
from joblib import load
from code_features import extract_code_features_from_path, detect_language_from_path
from code_similarity import compute_code_similarities

REFERENCE_FOLDER = "./code_reference"
MODEL_PATH = "code_classifier.joblib"

# Fallback weights if model is missing
W_COSINE = 0.4
W_LCS = 0.3
W_JACC = 0.3

def classify_label(score: float) -> str:
    # Custom thresholds tuned for your model’s actual score range
    if score >= 0.413:
        return "PLAGIARISED"
    elif score >= 0.407:
        return "LIKELY PLAGIARISED"
    else:
        return "NOT PLAGIARISED"




def compute_fallback_score(cosine, lcs_norm, jacc):
    return W_COSINE * cosine + W_LCS * lcs_norm + W_JACC * jacc


def detect_plagiarism_for_student(student_path: str):
    if not os.path.exists(student_path):
        raise FileNotFoundError(f"Student file '{student_path}' not found.")

    student_lang = detect_language_from_path(student_path)
    print(f"Detected student language: {student_lang}")

    student_feats = extract_code_features_from_path(student_path)

    # Try to load classifier model
    model = None
    if os.path.exists(MODEL_PATH):
        print(f"Loading trained model from {MODEL_PATH} ...")
        model = load(MODEL_PATH)
    else:
        print(f"Model file {MODEL_PATH} not found. Using fallback weighted score only.")

    results = []

    for fname in os.listdir(REFERENCE_FOLDER):
        ref_path = os.path.join(REFERENCE_FOLDER, fname)
        if not os.path.isfile(ref_path):
            continue

        # Only compare with same-language files
        try:
            ref_lang = detect_language_from_path(ref_path)
        except ValueError:
            continue

        if ref_lang != student_lang:
            continue

        ref_feats = extract_code_features_from_path(ref_path)
        cosine, lcs_norm, jacc = compute_code_similarities(student_feats, ref_feats)

        if model is not None:
            prob = model.predict_proba([[cosine, lcs_norm, jacc]])[0][1]
            final_score = prob
        else:
            final_score = compute_fallback_score(cosine, lcs_norm, jacc)

        results.append({
            "reference_file": fname,
            "cosine": cosine,
            "lcs_norm": lcs_norm,
            "jaccard": jacc,
            "final_score": final_score,
        })

    # Sort by final_score
    results.sort(key=lambda x: x["final_score"], reverse=True)
    return results


if __name__ == "__main__":
    # Example: check one student file
    student_path = "student_submissions/student1.c"  # Change this as needed

    matches = detect_plagiarism_for_student(student_path)

    print(f"\nPlagiarism results for: {student_path}\n")
    for r in matches:
        label = classify_label(r['final_score'])
        print(
            f"{r['reference_file']}: "
            f"{label} (score={r['final_score']:.3f}, "
            f"cosine={r['cosine']:.3f}, LCS={r['lcs_norm']:.3f}, "
            f"Jaccard={r['jaccard']:.3f})"
        )

