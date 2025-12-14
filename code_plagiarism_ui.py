# code_plagiarism_ui.py

import os
import streamlit as st

from detect_code_plagiarism import (
    detect_plagiarism_for_student,
    classify_label,
)

STUDENT_FOLDER = "student_submissions"


def list_student_files():
    if not os.path.isdir(STUDENT_FOLDER):
        return []
    files = []
    for fname in os.listdir(STUDENT_FOLDER):
        path = os.path.join(STUDENT_FOLDER, fname)
        if os.path.isfile(path):
            # only allow code files we support
            if fname.lower().endswith((".c", ".cpp", ".cc", ".cxx", ".java", ".py")):
                files.append(fname)
    return sorted(files)


def main():
    st.title("🧠 Plagiarism Detector – Code Module")
    st.write(
        "Select a student code file from the folder "
        f"`{STUDENT_FOLDER}` and run the plagiarism check "
        "against the reference code corpus."
    )

    student_files = list_student_files()
    if not student_files:
        st.warning(
            f"No student files found in `{STUDENT_FOLDER}`. "
            "Place one or more .c / .cpp / .java / .py files there."
        )
        return

    selected_file = st.selectbox("Choose a student file:", student_files)

    if st.button("Run Plagiarism Check"):
        student_path = os.path.join(STUDENT_FOLDER, selected_file)

        with st.spinner("Analyzing and comparing code..."):
            try:
                results = detect_plagiarism_for_student(student_path)
            except Exception as e:
                st.error(f"Error while running detection: {e}")
                return

        if not results:
            st.info("No reference files found to compare against.")
            return

        # Build table rows with labels and rounded scores
        table_rows = []
        for r in results:
            label = classify_label(r["final_score"])
            table_rows.append(
                {
                    "Reference File": r["reference_file"],
                    "Label": label,
                    "Score": f"{r['final_score']:.3f}",
                    "Cosine": f"{r['cosine']:.3f}",
                    "LCS": f"{r['lcs_norm']:.3f}",
                    "Jaccard": f"{r['jaccard']:.3f}",
                }
            )

        st.subheader("Similarity Results")
        st.table(table_rows)

        # Highlight top match
        best = results[0]
        best_label = classify_label(best["final_score"])
        st.success(
            f"Most similar: **{best['reference_file']}** → "
            f"**{best_label}** (score={best['final_score']:.3f})"
        )


if __name__ == "__main__":
    main()
