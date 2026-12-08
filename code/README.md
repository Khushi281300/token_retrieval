# `token_retrieval` — Uncertainty-Triggered RAG & Decoding Evaluation

> **Snapshot Commit:** `5ffc461bb6eb5b8043bfb04b6d82d0d1962b8d59` (tag `code-5ffc461`)  
> **Research Question:** Does the decoding method change when an uncertainty-triggered RAG system decides to retrieve, and does it change answer quality at the same retrieval rate?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Khushi281300/token_retrieval/blob/main/code/notebooks/01_colab_reproduce_and_eval.ipynb)

---

## 1. Directory Structure

```text
code/
├── analysis/          # Generated publication figures (PNG and PDF)
├── configs/           # Decoder configs, calibrated thresholds, and run template
├── data/              # Sample QA fixture for local smoke tests
├── notebooks/         # Colab and Kaggle reproduction notebooks
├── scripts/           # Experiment runner, baseline script, and plotting script
├── src/               # Core modules (decoders, scoring, metrics, retriever, pipeline)
├── tests/             # Unit tests for scoring, metrics, and BM25 retrieval
├── conftest.py
├── requirements.txt
└── smoke_test.py      # Verification of raw vs processed token logit extraction
```

---

## 2. Quickstart: Smoke Test

Run the verification test:

```bash
python smoke_test.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

This verifies:
1. Model generates tokens cleanly.
2. Raw logits (`output_logits`) and decoder-processed scores (`output_scores`) are tracked per token.
3. Next-token entropy $H(P_t)$ and log-probability $\log P(w_t)$ are computed in nats.
4. Offline triggers (`min_prob`, `max_entropy`, `mean_nll`) align under teacher forcing.
