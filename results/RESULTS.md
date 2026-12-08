# Experimental Results Summary (`5ffc461`)

**Run Date:** 2 December 2026 (`15:43`–`22:19` local)  
**Git Commit:** `5ffc461bb6eb5b8043bfb04b6d82d0d1962b8d59` (`code/`)  
**Model:** `allenai/OLMo-2-1124-7B-Instruct` (4-bit NF4, `float16` compute, `transformers==5.20.2`)  
**Dataset:** `mandarjoshi/trivia_qa` (`rc.wikipedia`, seed 42): Dev $N = 500$, Test $N = 1{,}000$, pooled BM25 corpus  
**Hardware:** NVIDIA RTX 4090 Laptop GPU (16 GB VRAM), Windows

---

## 1. Phase 1: Dev Calibration ($N = 500$)

Calibrated Maximum Token Entropy (MTE) cut-offs $\tau$ in **nats** via raw forward-pass scoring (`score_tokens`, `output_logits`), with 1,000-resample 95% bootstrap confidence intervals:

| Draft Decoder | $\tau @ 20\%$ [95% CI] | $\tau @ 40\%$ [95% CI] | $\tau @ 60\%$ [95% CI] | Cohen's $\kappa$ vs Greedy @ 40% |
| :--- | :---: | :---: | :---: | :---: |
| **Greedy** | 3.6472 [3.2805, 4.0064] | **2.2122** [2.0362, 2.4054] | 1.4718 [1.3054, 1.6165] | 1.0000 (ref) |
| **Beam Search ($B=5$)** | 3.3877 [3.0379, 3.6596] | 2.1147 [1.9359, 2.2795] | 1.4657 [1.3136, 1.5718] | 0.8083 |
| **Contrastive Search ($\alpha=0.6, k=4$)** | 3.4687 [3.1543, 3.8524] | 2.1414 [1.9696, 2.3336] | 1.3705 [1.2178, 1.5440] | 0.8583 |
| **Nucleus Sampling ($T=0.7, p=0.9$, 3 seeds)** | 3.6918 [3.5549, 4.0195] | 2.2463 [2.1229, 2.3388] | 1.4759 [1.3646, 1.5485] | 0.7963 |

- **Fixed Threshold (Reference):** $\tau_{\text{fixed}} = 2.2122\text{ nats}$ (Greedy @ 40%).
- **Teacher-Forced Scoring Control (Identical Greedy Drafts):**
  - Raw forward-pass scoring (Greedy / Beam / Nucleus): Mean Max-Entropy $= 2.2592\text{ nats}$, Trigger Rate $= 40.0\%$.
  - Contrastive penalty-adjusted scoring (`output_scores`): Mean Max-Entropy $= 2.4836\text{ nats}$, Trigger Rate $= 47.4\%$ ($+7.4\%$ artificial inflation from decoding penalty distortion).

---

## 2. Phase 2–3: Held-Out Test Set Results ($N = 1{,}000$)

*(Post-retrieval answer decoder fixed to Greedy for Tables 1 and 2.)*

### Table 1: Fixed Threshold ($\tau_{\text{fixed}} = 2.2122$)

| Draft Decoder | Retrieval Rate | Answer F1 | Exact Match (EM) |
| :--- | :---: | :---: | :---: |
| **Greedy** | 41.8% | 0.6396 | 0.5540 |
| **Beam Search ($B=5$)** | 39.5% | 0.6268 | 0.5250 |
| **Contrastive Search** | 38.6% | 0.6394 | 0.5610 |
| **Nucleus Sampling (3 seeds)** | 43.1% ($\pm 0.4\%$) | 0.6347 | 0.5487 |

### Table 2: Matched Retrieval Rate (~40%, Equivalence Margin $\pm 0.025$ F1)

| Draft Decoder | Calibrated $\tau$ | Test Retrieval Rate | Answer F1 | $\Delta$F1 vs Greedy [95% CI], $p$-value | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Greedy** | 2.2122 | 41.8% | 0.6396 | reference | — |
| **Beam Search** | 2.1147 | 42.1% | 0.6334 | $-0.0062$ [$-0.021, +0.007$], $p = 0.432$ | **Equivalent** |
| **Contrastive Search** | 2.1414 | 39.7% | 0.6424 | $+0.0027$ [$-0.011, +0.015$], $p = 0.694$ | **Equivalent** |
| **Nucleus Sampling** | 2.2463 | 42.2% | 0.6334 | $-0.0062$ [$-0.018, +0.005$], $p = 0.294$ | **Equivalent** |

**Interpretation (RQ1a & RQ1b):** Under raw forward-pass scoring, Greedy-calibrated thresholds transfer cleanly across all four decoders. At matched retrieval rates, every decoder stays tightly within the pre-registered $\pm 0.025$ F1 equivalence band ($|\Delta\text{F1}| \le 0.0062$, all $p \ge 0.294$).

### Table 3: Answer-Decoder Context Copy Penalty ($N = 418$ Triggered Questions)

| Answer Decoder | Answer F1 | Exact Match (EM) | 3-Gram Copy Rate |
| :--- | :---: | :---: | :---: |
| **Greedy** | 0.5298 | 0.4163 | 0.2535 |
| **Contrastive Search ($\alpha=0.6, k=4$)** | 0.5449 | 0.4234 | 0.2382 |

- **$\Delta\text{CopyRate}_3 = -0.0154$**, 95% CI $[-0.0354, +0.0082]$, $p = 0.202$.
- **Pre-registered criterion ($\Delta < -0.05$):** **NOT CONFIRMED** ($p = 0.202$).
- *(Note: The apparent $-8.01\%$ copy penalty seen in the superseded 1–2 Dec `e9f7646`/`7bf6eae` run was an artefact of a broken `DynamicCache` mutation in `src/contrastive.py` that produced `<<<<` loops; fixed in `aa085ac`/`5ffc461`.)*

### Table 4: Reference Baselines ($N = 1{,}000$)

| Baseline | Retrieval Rate | Answer F1 | Exact Match (EM) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **No Retrieval** | 0.0% | 0.5443 | 0.4570 | Pure parametric generation |
| **Random Trigger (~40%)** | 37.4% | 0.5860 | 0.4940 | Greedy beats random by $+0.0536$ F1 |
| **Always Retrieve** | 100.0% | 0.6652 | 0.5750 | BM25 Recall@3 $= 95.6\%$ |
| **Oracle (Best-of-Both)** | 100.0% max | 0.7457 | 0.6570 | Per-question upper bound |

---

## 3. Files in This Directory

- `full_experiment_20261202_154352.json` — Aggregate summary JSON for Tables 1–4.
- `dev_calibration_latest.json` — Dev calibration thresholds ($N=500$), $\kappa$, and teacher-forced controls.
- `experiment_records_20261202_154352.jsonl` — Per-item evaluation records.
- `test_cache_5ffc461.jsonl` — Cached drafts, passages, and answers across all decoders ($N=1,000$).
- `run_log.txt` — Console execution log (sanitized of local user paths and unrelated host lines).
- `README_results.txt` — Original run notes (sanitized of local workstation identifiers).
