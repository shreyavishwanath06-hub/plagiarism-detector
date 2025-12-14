# report_web_search.py

"""
Google-based 'search-then-compare' for report plagiarism.

This module:
1) Extracts key phrases from a student report.
2) Uses Google Custom Search JSON API to search the web.
3) Returns candidate texts (title + snippet) for further similarity analysis.

You must set these environment variables:
- GOOGLE_API_KEY
- GOOGLE_CSE_ID
"""

import os
import re
from typing import List, Dict

import requests

from report_features import clean_text


def extract_search_phrases(text: str, max_phrases: int = 3) -> List[str]:
    """
    Extract a few key phrases from the report text to use as Google queries.
    Simple heuristic:
      - split into sentences
      - pick the longest / most content-heavy sentences
      - truncate each to ~8–12 words for a query string
    """
    cleaned = clean_text(text)
    # Split into rough sentences
    sentences = re.split(r"[.!?]", cleaned)
    sentences = [s.strip() for s in sentences if s.strip()]

    # Sort by length descending (longer sentences often carry more context)
    sentences.sort(key=lambda s: len(s.split()), reverse=True)

    phrases: List[str] = []
    for s in sentences:
        words = s.split()
        if len(words) < 4:
            continue
        # Take a slice of the sentence to keep query concise
        snippet_words = words[: min(len(words), 12)]
        phrase = " ".join(snippet_words)
        phrases.append(phrase)
        if len(phrases) >= max_phrases:
            break

    # Fallback if nothing found
    if not phrases:
        phrases = [cleaned[:80]]
    return phrases


def google_custom_search(query: str, num_results: int = 5) -> List[Dict]:
    """
    Call Google Custom Search JSON API for a single query.
    Returns a list of items with 'title', 'snippet', and 'link'.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    cse_id = os.getenv("GOOGLE_CSE_ID")

    if not api_key or not cse_id:
        raise RuntimeError(
            "Missing GOOGLE_API_KEY or GOOGLE_CSE_ID environment variables "
            "for Google Custom Search."
        )

    endpoint = "https://www.googleapis.com/customsearch/v1"
    params = {
        "key": api_key,
        "cx": cse_id,
        "q": query,
        "num": num_results,
    }

    resp = requests.get(endpoint, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    items = data.get("items", [])
    results: List[Dict] = []

    for item in items:
        title = item.get("title", "")
        snippet = item.get("snippet", "")
        link = item.get("link", "")
        results.append(
            {
                "title": title,
                "snippet": snippet,
                "link": link,
            }
        )

    return results


def search_web_candidates(student_text: str, max_results: int = 10) -> List[Dict]:
    """
    High-level function that:
      1) Extracts a few key phrases from the student report.
      2) Runs Google search for each phrase.
      3) Collects candidate texts (title + snippet) as 'sources'.

    Returns a list of candidate dicts:
      - 'id': the URL
      - 'text': combined title + snippet
    """
    phrases = extract_search_phrases(student_text, max_phrases=3)
    candidates: List[Dict] = []

    for phrase in phrases:
        try:
            search_results = google_custom_search(phrase, num_results=5)
        except Exception as e:
            print(f"Error calling Google for phrase '{phrase}': {e}")
            continue

        for item in search_results:
            url = item["link"]
            text = (item["title"] or "") + "\n" + (item["snippet"] or "")
            candidates.append(
                {
                    "id": url,
                    "text": text,
                }
            )

    # Optional: de-duplicate by URL
    unique_by_url = {}
    for cand in candidates:
        unique_by_url[cand["id"]] = cand

    # Limit total candidates
    limited = list(unique_by_url.values())[:max_results]
    return limited
