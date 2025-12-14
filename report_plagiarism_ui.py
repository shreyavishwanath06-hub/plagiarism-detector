# report_plagiarism_ui.py

import os
from typing import List, Dict

import streamlit as st

from detect_report_plagiarism import detect_report_plagiarism_for_student
from detect_report_plagiarism_web import detect_report_plagiarism_web


STUDENT_FOLDER = "report_submissions"


def list_student_reports() -> List[str]:
    """Return a sorted list of student report files."""
    if not os.path.isdir(STUDENT_FOLDER):
        return []
    files = []
    for fname in os.listdir(STUDENT_FOLDER):
        path = os.path.join(STUDENT_FOLDER, fname)
        if os.path.isfile(path) and fname.lower().endswith(".txt"):
            files.append(fname)
    return sorted(files)


def label_to_color(label: str) -> str:
    """Map label text to a background color."""
    if label == "PLAGIARISED":
        return "#ff4d4d"  # red
    elif label == "LIKELY PLAGIARISED":
        return "#ffa94d"  # orange
    else:
        return "#69db7c"  # green


def main():
    st.set_page_config(page_title="Plagiarism Detector – Reports", page_icon="📄")
    st.title("📄 Plagiarism Detector – Report Module")

    st.write(
        "Select a student report from the folder "
        f"`{STUDENT_FOLDER}` and choose whether to compare it against "
        "the local corpus or the web (Google Custom Search)."
    )

    # --- Student report selection --- #
    student_files = list_student_reports()
    if not student_files:
        st.warning(
            f"No student reports found in `{STUDENT_FOLDER}`.\n\n"
            "Place one or more `.txt` files in that folder."
        )
        return

    selected_report = st.selectbox("Choose a student report:", student_files)

    # --- Mode selection --- #
    mode = st.radio(
        "Detection mode:",
        ["Local corpus (offline)", "Web search (Google Custom Search)"],
        help=(
            "Local corpus mode compares against files in your institutional repository.\n"
            "Web mode sends key phrases to Google Custom Search and compares against "
            "top results using TF-IDF, n-grams and sentence embeddings."
        ),
    )

    run_button_label = (
        "Run Local Plagiarism Check" if mode.startswith("Local") else "Run Web Plagiarism Check"
    )

    if st.button(run_button_label):
        student_path = os.path.join(STUDENT_FOLDER, selected_report)

        with st.spinner("Analyzing report and comparing sources..."):
            try:
                if mode.startswith("Local"):
                    results = detect_report_plagiarism_for_student(student_path)
                else:
                    results = detect_report_plagiarism_web(student_path)
            except Exception as e:
                st.error(f"Error while running detection: {e}")
                return

        if not results:
            st.info("No comparison sources were found for this mode.")
            return

        st.subheader("Similarity Results")

        # Build rows for display
        table_rows: List[Dict] = []
        for r in results:
            # local mode uses 'source_file', web mode uses 'source_id' (URL)
            source_id = r.get("source_file") or r.get("source_id", "")
            label = r.get("label", "UNKNOWN")

            row = {
                "Source": source_id,
                "Label": label,
                "Score": round(r["final_score"], 3),
                "TF-IDF": round(r["tfidf_sim"], 3),
                "N-gram": round(r["ngram_jacc"], 3),
                "Embedding": round(r["embedding_sim"], 3),
            }
            table_rows.append(row)

        st.table(table_rows)

        # Highlight best match (first result)
        best = results[0]
        best_source = best.get("source_file") or best.get("source_id", "")
        best_label = best.get("label", "UNKNOWN")
        color = label_to_color(best_label)

        st.markdown(
            f"""
            <div style="
                margin-top: 1rem;
                padding: 0.75rem 1rem;
                border-radius: 0.5rem;
                background-color: #f1f3f5;
                border: 1px solid #dee2e6;
            ">
                <b>Most similar source:</b><br/>
                <code>{best_source}</code><br/>
                <span style="
                    display:inline-block;
                    margin-top: 0.5rem;
                    padding: 0.15rem 0.6rem;
                    border-radius: 999px;
                    font-weight: 600;
                    font-size: 0.9rem;
                    color: #ffffff;
                    background-color: {color};
                ">
                    {best_label} · score={best['final_score']:.3f}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
