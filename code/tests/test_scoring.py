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


def test_contrastive_search_does_not_mutate_cache():
    import torch
    from src.contrastive import contrastive_search_generate

    class DummyMutableCache:
        def __init__(self, seq_len):
            self.seq_len = seq_len

    class DummyOutput:
        def __init__(self, logits, hidden_states, past_key_values):
            self.logits = logits
            self.hidden_states = hidden_states
            self.past_key_values = past_key_values

    class DummyModel:
        def __call__(self, input_ids, past_key_values=None, output_hidden_states=True):
            b, s = input_ids.shape
            if past_key_values is None:
                cache = DummyMutableCache(s)
                logits = torch.zeros(b, s, 10)
                logits[:, :, 2] = 5.0
                logits[:, :, 3] = 4.0
                hidden = (torch.randn(b, s, 8),)
            else:
                # Simulate DynamicCache in-place mutation across candidates
                past_key_values.seq_len += s
                observed_lens.append(past_key_values.seq_len)
                cache = past_key_values
                logits = torch.zeros(b, 1, 10)
                logits[:, :, 2] = 5.0
                logits[:, :, 3] = 4.0
                hidden = (torch.randn(b, 1, 8),)
            return DummyOutput(logits=logits, hidden_states=hidden, past_key_values=cache)

    observed_lens = []
    model = DummyModel()
    prompt_ids = torch.tensor([[1, 4, 5]])
    out = contrastive_search_generate(model, prompt_ids, max_new_tokens=3, penalty_alpha=0.6, top_k=4, eos_token_id=9)

    assert out.sequences.shape[1] == 6
    # Step 0 candidates see seq_len 4 (3+1), advance sees 4; Step 1 candidates see 5 (4+1), advance sees 5
    assert max(observed_lens) == 6


def test_decoder_engine_no_silent_fallback_and_git_hash_fallback(monkeypatch, tmp_path):
    import os
    import pytest
    import torch
    from unittest.mock import MagicMock
    from src.decoders import DecoderEngine
    from scripts.run_experiments import get_git_commit_hash

    # 1. Verify get_git_commit_hash reads .git/HEAD cleanly without git binary
    fake_repo = tmp_path / "repo"
    (fake_repo / ".git" / "refs" / "heads").mkdir(parents=True)
    (fake_repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (fake_repo / ".git" / "refs" / "heads" / "main").write_text("abc1234deadbeef\n", encoding="utf-8")
    monkeypatch.setenv("PATH", "")
    assert get_git_commit_hash(repo_root=str(fake_repo)) == "abc1234deadbeef"

    # 2. Verify DecoderEngine fails loudly when CONTRASTIVE_IMPL=hub raises (no silent fallback)
    from transformers import BatchEncoding
    monkeypatch.setenv("CONTRASTIVE_IMPL", "hub")
    tok = MagicMock()
    tok.pad_token_id = 0
    tok.eos_token_id = 1
    tok.return_value = BatchEncoding({"input_ids": torch.tensor([[2, 3]])})
    tok.decode.return_value = "test"
    model = MagicMock()
    model.generate.side_effect = ValueError("Simulated Hub failure")
    engine = DecoderEngine(model=model, tokenizer=tok, device="cpu")
    with pytest.raises(ValueError, match="Simulated Hub failure"):
        engine.generate("Question: hi", decoder_type="contrastive_search")
