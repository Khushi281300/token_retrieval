"""
Unit tests for core uncertainty metrics and statistical testing functions.
"""

import math
import torch
import numpy as np
from src.metrics import (
    compute_entropy_from_logits,
    compute_token_log_prob,
    compute_token_prob,
    compute_msp,
    compute_f1,
    compute_exact_match,
    compute_copy_rate,
    compute_cohen_kappa,
    paired_bootstrap_test
)


def test_entropy_computation():
    # Uniform distribution over 4 classes: H = ln(4) nats
    uniform_logits = torch.zeros(4)
    ent_nats = compute_entropy_from_logits(uniform_logits, unit="nats")
    assert math.isclose(ent_nats, math.log(4.0), rel_tol=1e-5)

    ent_bits = compute_entropy_from_logits(uniform_logits, unit="bits")
    assert math.isclose(ent_bits, 2.0, rel_tol=1e-5)

    # Deterministic distribution: H = 0
    det_logits = torch.tensor([100.0, -100.0, -100.0])
    ent_det = compute_entropy_from_logits(det_logits, unit="nats")
    assert math.isclose(ent_det, 0.0, abs_tol=1e-4)


def test_f1_and_exact_match():
    pred = "Paris is the capital of France"
    gold = ["Paris", "City of Paris"]

    # Gold alias matches
    f1 = compute_f1(pred, gold)
    em = compute_exact_match(pred, gold)
    assert f1 > 0.3
    assert em == 0.0  # Not an exact match string

    # Exact match case
    assert compute_exact_match("Paris", gold) == 1.0
    assert compute_f1("Paris", gold) == 1.0

    # Normalization check (articles and punctuation)
    assert compute_exact_match("the Paris.", ["Paris"]) == 1.0


def test_copy_rate():
    context = "The Apollo 11 mission landed on the Moon in July 1969."
    
    # 3-gram: "landed on the", "on the Moon"
    ans_copy = "The mission landed on the Moon safely."
    cr = compute_copy_rate(ans_copy, context, n=3)
    assert cr > 0.0

    # No overlap
    ans_none = "Zebras graze peacefully in Africa."
    assert compute_copy_rate(ans_none, context, n=3) == 0.0


def test_cohen_kappa():
    # Perfect agreement
    a = [True, False, True, True, False]
    b = [True, False, True, True, False]
    assert math.isclose(compute_cohen_kappa(a, b), 1.0, rel_tol=1e-5)

    # Moderate agreement
    b_mod = [True, False, True, False, False]
    k = compute_cohen_kappa(a, b_mod)
    assert 0.0 < k < 1.0


def test_paired_bootstrap():
    # Distinct distributions: A clearly higher than B
    scores_a = [0.8, 0.9, 0.85, 0.88, 0.92] * 20
    scores_b = [0.4, 0.45, 0.42, 0.39, 0.41] * 20

    res = paired_bootstrap_test(scores_a, scores_b, num_bootstraps=500)
    assert res["mean_diff"] > 0.35
    assert res["ci_lower"] > 0.30
    assert res["p_value"] < 0.01

    # Identical distributions: Diff == 0
    res_ident = paired_bootstrap_test(scores_a, scores_a, num_bootstraps=500)
    assert math.isclose(res_ident["mean_diff"], 0.0, abs_tol=1e-4)
    assert res_ident["p_value"] > 0.90
