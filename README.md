# Akshara NLP — Grounded & Observable Retrieval-Augmented Agents

This repository brings together the research proposal, literature survey (30 papers), presentation deck, experimental protocols, working pilot codebase, and verified test results for building **cheaper, grounded, and debuggable LLM coding agents**.

---

## 1. The Big Picture: Problem & Full 3-Layer Architecture

Frontier LLM agents perform well on isolated function benchmarks yet struggle on real repositories (`< 2%` solved on SWE-bench by early frontier models). Across our 30-paper survey (`literature_survey/`), three core failure modes emerge, and our project addresses all three with a unified three-layer design:

| Layer | Problem Addressed | Mechanism | Status |
| :--- | :--- | :--- | :--- |
| **Layer 1: Adaptive Retrieval Gate** | Coding agents search entire repositories wastefully (and adaptive RAG can burn 55–80 LM calls per query) | Run a short draft and trigger localized retrieval only when token uncertainty exceeds cut-off $\tau$ (entropy or top-1/top-2 logit margin $g_t = z_{(1)} - z_{(2)}$) | **Built & tested on QA** (`code/`, `N = 500` dev + `N = 1,000` TriviaQA test at `5ffc461`) |
| **Layer 2: Grounded Code Decoding** | After retrieving context, models still invent nonexistent APIs or repeat boilerplate | Contrastive Decoding (`Qwen-2.5-Coder-7B` expert vs `1.5B` amateur sharing a tokenizer inside plausibility set) with single-model Contrastive Search fallback | **Proposed** (grounded in Papers 18, 29, 30) |
| **Layer 3: Observable Sandbox** | Up to `36.9%` of *successful* deep-research trajectories hide errors; output-only logs leave attribution near random (`14.2%` step accuracy) | Full-trace logging `(prompts, outputs, tool logs)`, Docker checkpoints with unit tests after every patch, and rollback to the earliest decisive error `(i*, t*)` | **Proposed** (grounded in Papers 6–9) |

---

## 2. What Is Implemented & Tested So Far (`token_retrieval`, Commit `5ffc461`)

As the empirical foundation for **Layer 1 & Layer 2**, we built and evaluated `token_retrieval` (`code/`, commit `5ffc461bb6eb5b8043bfb04b6d82d0d1962b8d59`) using `allenai/OLMo-2-1124-7B-Instruct` (4-bit NF4, `float16` compute) on `TriviaQA` (`500` dev calibration questions, `1,000` held-out test questions, pooled BM25 index with `95.6%` Recall@3).

We tested whether swapping the draft decoder (**Greedy**, **Beam Search**, **Contrastive Search**, **Nucleus Sampling**) changes when uncertainty-triggered retrieval fires, or degrades answer quality at matched retrieval rates:

| Test Regime | Greedy | Beam Search | Contrastive Search | Nucleus (3 seeds) |
| :--- | :---: | :---: | :---: | :---: |
| **Fixed Threshold** ($\tau = 2.2122$) | `41.8%` ret / `0.6396` F1 | `39.5%` ret / `0.6268` F1 | `38.6%` ret / `0.6394` F1 | `43.1%` ret / `0.6347` F1 |
| **Matched ~40% Rate** ($\Delta$F1 vs Greedy) | `0.6396` F1 (ref) | `0.6334` (`p = 0.432`, Eq.) | `0.6424` (`p = 0.694`, Eq.) | `0.6334` (`p = 0.294`, Eq.) |

*Reference baselines (`N = 1,000`): No Retrieval `0.5443` F1 · Random (~40%) `0.5860` F1 · Always Retrieve `0.6652` F1 · Oracle `0.7457` F1.*

### Key Empirical Takeaways
- **Raw forward-pass calibration transfers across decoders:** All four decoders stay well inside the pre-registered `±0.025` F1 equivalence margin at matched retrieval rates (`all p ≥ 0.294`).
- **Decoder-modified scores must not be used for triggering:** Scoring identical Greedy drafts with Contrastive Search's penalty-modified logits inflates retrieval triggers from `40.0%` to `47.4%` (`mean max H`: `2.2592 -> 2.4836` nats).
- **Answer-decoder copy penalty not confirmed:** On `418` triggered test questions, Contrastive Search answered at `0.5449` F1 (`0.2382` 3-gram copy rate) vs Greedy `0.5298` F1 (`0.2535` copy rate), giving $\Delta\text{CopyRate}_3 = -0.0154$ (`p = 0.202`). An apparent copy penalty in an earlier superseded run was caused by a broken KV-cache fallback.

---

## 3. Roadmap & Upcoming Work

1. **Precision & Calibration Replication:** Re-run `token_retrieval` unquantized in FP16/BF16 on a `≥ 24 GB` GPU with a pinned Hub contrastive-search revision.
2. **Multi-Hop & Code Gate Evaluation:** Extend testing beyond TriviaQA to `2WikiMultihopQA`, `HotpotQA`, and fixed-prefix (`k = 16–20`) **TARG** logit-margin gates on code drafts (`SWE-bench Lite`).
3. **Layer 2 Integration:** Build and evaluate dual-model **Contrastive Decoding** (`7B` expert vs `1.5B` amateur) paired with localized AST code retrieval.
4. **Layer 3 Sandbox Rollback:** Implement full-trace execution logging and test-driven rollback to earliest decisive error `(i*, t*)` in Docker sandboxes.

---

## 4. Repository Structure

```text
.
├── README.md                 # Full project vision, Layer 1 findings, roadmap, and caveats
├── code/                     # Clean snapshot of token_retrieval (commit 5ffc461, tag code-5ffc461)
├── literature_survey/
│   ├── survey.md             # Narrative synthesis of the 30 papers + intro & research gap
│   ├── survey.pdf            # Exported PDF of the literature survey
│   ├── papers.md             # 30-row, 11-column verified comparison table
│   └── papers/               # Downloaded PDFs (01_ReAct_2023.pdf – 30_ContrastiveDecoding_2023.pdf)
├── reports/
│   ├── PROTOCOL.md           # Pre-registered experimental protocol & amendment log
│   ├── EXECUTION_PLAN.md     # Locked pre-registration plan & statistical margins
│   └── technical_report.md   # Full empirical report for commit 5ffc461
├── results/
│   ├── RESULTS.md            # Summary tables & deviations for the clean 5ffc461 run
│   ├── full_experiment_20261202_154352.json
│   ├── dev_calibration_latest.json
│   ├── experiment_records_20261202_154352.jsonl
│   ├── test_cache_5ffc461.jsonl
│   ├── README_results.txt    # Original run notes (sanitized)
│   └── run_log.txt           # Console execution log (sanitized)
└── slides/
    └── Research_presentation.pptx   # Updated 27-slide deck reflecting 5ffc461 results
```

---

## 5. How to Reproduce the Existing Experiment (`code/`)

```bash
cd code
pip install -r requirements.txt

# 1. Verify token logit extraction
python smoke_test.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

# 2. Run dev calibration (N=500) and test evaluation (N=1,000)
python scripts/run_experiments.py \
  --model allenai/OLMo-2-1124-7B-Instruct \
  --dataset trivia_qa \
  --num_dev 500 \
  --num_test 1000 \
  --max_draft_tokens 64 \
  --max_answer_tokens 32 \
  --score_type raw \
  --unit nats \
  --load_in_4bit \
  --output_dir runs
```

> Do **not** set `CONTRASTIVE_IMPL=local` until the remaining half-precision normalization bug in `code/src/contrastive.py` is fixed. Use the default Hugging Face Hub implementation (`transformers==5.20.2`).

---

## 6. Disclosed Limitations & Protocol Caveats

1. **4-Bit Quantisation:** [`reports/EXECUTION_PLAN.md`](reports/EXECUTION_PLAN.md) specifies unquantized FP16/BF16 weights for reported results. Because unquantized 7B weights exceed a `16 GB` GPU (`RTX 4090 Laptop`), this run used **4-bit NF4 (`float16` compute)**, which can introduce minor logit quantization noise.
2. **Test Split Run Twice:** [`reports/PROTOCOL.md`](reports/PROTOCOL.md) specifies evaluating the `N = 1,000` test split once. After the initial 1–2 Dec run suffered a silent `DynamicCache` corruption bug in the local contrastive fallback (`<<<<` repetition across all Contrastive Search outputs), the bug was fixed (`aa085ac`/`5ffc461`), dev thresholds were recalibrated, and the test split was run cleanly a second time.
3. **Unpinned Hub Contrastive Revision:** `CONTRASTIVE_HUB_REVISION` is defined in `code/src/decoders.py` but not passed into `generate()`, so the run pulled the live Hub head of `transformers-community/contrastive-search` (verified `0/1,000` corrupt outputs and `top_k=1` matching Greedy).
4. **TriviaQA Only:** Multi-hop datasets listed in the execution plan (`2WikiMultihopQA` and `HotpotQA`) have not been run yet.
5. **RQ1c Copy-Rate Hypothesis Not Confirmed:** Contrastive Search did not produce a significant 3-gram context copy-rate drop (`p = 0.202`).
