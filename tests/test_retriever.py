"""
Unit tests for BM25 retriever and Recall@k.
"""

from src.retriever import LocalBM25Retriever
from src.data_loader import check_recall_at_k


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
