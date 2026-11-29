"""
Unit tests for token slicing and draft cutting.
"""

from src.scoring import cut_draft_at_first_newline_or_eos, compute_distinct_n


def test_cut_draft_at_first_newline():
    text_with_newline = "Paris is the capital of France.\nIt has a population of over 2 million."
    cut = cut_draft_at_first_newline_or_eos(text_with_newline)
    assert cut == "Paris is the capital of France."

    # Multiple newlines
    multi = "Line 1\n\nLine 2"
    assert cut_draft_at_first_newline_or_eos(multi) == "Line 1"

    # Text without newline
    no_nl = "Paris is the capital of France."
    assert cut_draft_at_first_newline_or_eos(no_nl) == no_nl


def test_distinct_n():
    repetitive_text = "the cat the cat the cat"
    d1 = compute_distinct_n(repetitive_text, n=1)
    d2 = compute_distinct_n(repetitive_text, n=2)

    assert d1 < 1.0
    assert d2 < 1.0

    diverse_text = "The quick brown fox jumps over the lazy dog"
    assert compute_distinct_n(diverse_text, n=1) > 0.8
