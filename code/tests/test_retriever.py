"""
Unit tests for BM25 retriever and Recall@k.
"""

from src.retriever import LocalBM25Retriever
from src.data_loader import check_recall_at_k, extract_relevant_passage_window


def test_bm25_retriever():
    corpus = [
        {"id": "doc_1", "title": "France", "text": "Paris is the capital and most populous city of France."},
        {"id": "doc_2", "title": "Germany", "text": "Berlin is the capital of Germany and one of its 16 states."},
        {"id": "doc_3", "title": "Italy", "text": "Rome is the capital city and a special comune of Italy."}
    ]

    retriever = LocalBM25Retriever(corpus)
    results = retriever.retrieve("capital of France", top_k=2)

    assert len(results) == 2
    assert results[0]["id"] == "doc_1"


def test_recall_at_k():
    passages = [
        {"id": "doc_1", "text": "Paris is the capital of France."},
        {"id": "doc_2", "text": "Berlin is a city in Europe."}
    ]

    # Matching alias
    assert check_recall_at_k(passages, gold_aliases=["Paris", "City of Paris"], k=1) is True

    # Matching in top 2 but not top 1
    assert check_recall_at_k(passages, gold_aliases=["Berlin"], k=1) is False
    assert check_recall_at_k(passages, gold_aliases=["Berlin"], k=2) is True

    # No match
    assert check_recall_at_k(passages, gold_aliases=["Madrid"], k=2) is False


def test_extract_relevant_passage_window():
    filler_prefix = "filler text " * 200
    target_snippet = "Marie Curie discovered polonium and radium in Paris."
    filler_suffix = "more unrelated history " * 200
    long_article = filler_prefix + target_snippet + filler_suffix

    window = extract_relevant_passage_window(long_article, ["polonium", "radium"], max_chars=400)
    assert len(window) <= 400
    assert "polonium" in window and "Marie Curie" in window

    # Fallback to beginning if no term matches
    fallback_window = extract_relevant_passage_window(long_article, ["nonexistentkeyword"], max_chars=200)
    assert len(fallback_window) <= 200
    assert fallback_window.startswith("filler text")
