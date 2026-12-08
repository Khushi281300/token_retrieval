# Empirical Technical Report (`5ffc461`): Decoding Methods in Uncertainty-Triggered RAG

**Date:** December 2026  
**Code Snapshot:** `token_retrieval` commit `5ffc461bb6eb5b8043bfb04b6d82d0d1962b8d59`  
**Model:** `allenai/OLMo-2-1124-7B-Instruct` (4-bit NF4, `float16` compute)  
**Benchmark:** `mandarjoshi/trivia_qa` (`rc.wikipedia`, seed 42; Dev $N = 500$, Test $N = 1{,}000$)

---

## Abstract

Uncertainty-triggered Retrieval-Augmented Generation (RAG) monitors next-token predictive entropy during draft generation and invokes retrieval only when $\max_t H(P_t) > \tau$. Because prior systems calibrated $\tau$ exclusively under greedy decoding, it remained open whether alternative draft decoders (Beam Search, Contrastive Search, Nucleus Sampling) shift retrieval frequency, break calibration transferability, or degrade answer quality at matched retrieval rates—and whether Contrastive Search's repetition penalty suppresses verbatim copying of retrieved facts during answer generation. Evaluating `allenai/OLMo-2-1124-7B-Instruct` across 500 dev and 1,000 test TriviaQA questions under single-pass raw forward scoring (`output_logits`), we show: (1) all four decoders remain within the pre-registered $\pm 0.025$ F1 equivalence band at matched ~40% retrieval rates ($|\Delta\text{F1}| \le 0.0062$, all $p \ge 0.294$); (2) evaluating decoder-penalized `output_scores` on identical greedy drafts artificially inflates Contrastive Search retrieval triggering from $40.0\%$ to $47.4\%$; and (3) on 418 triggered test questions, Contrastive Search does **not** confirm the pre-registered post-retrieval context copy penalty ($\Delta\text{CopyRate}_3 = -0.0154$, $p = 0.202$; Contrastive F1 $0.5449$ vs Greedy $0.5298$). Earlier apparent copy penalties in superseded 1–2 Dec runs were caused by a mutated `DynamicCache` bug in the local contrastive fallback.

---

## 1. Research Questions & Protocol

Following [`PROTOCOL.md`](PROTOCOL.md) and [`EXECUTION_PLAN.md`](EXECUTION_PLAN.md):

- **RQ1a (Fixed-Threshold Shift):** Does varying the draft decoder under a greedy-calibrated fixed cut-off ($\tau_{\text{fixed}} = 2.2122$ nats) alter retrieval frequency or answer F1/EM?
- **RQ1b (Matched Retrieval Rate):** When $\tau$ is calibrated per decoder for a ~40% target retrieval rate on dev ($N=500$), does any F1 difference exceed the pre-registered equivalence margin ($|\Delta\text{F1}| > 0.025$, $p < 0.05$)?
- **RQ1c (Answer-Decoder Context Copy Penalty):** Conditioned on retrieved passages, does Contrastive Search suppress 3-gram context copying by $\Delta\text{CopyRate}_3 < -0.05$ compared to Greedy decoding?

### Scoring & Grounding Architecture
- **Newline-Cut Drafts:** Drafts are capped at 64 tokens and truncated at the first newline or EOS token before scoring (`\n` inflated token entropy on Day-1 verification).
- **Raw Forward-Pass Scoring (`score_tokens`):** Next-token probabilities $P(w_t \mid w_{<t})$ and Shannon entropy $H(P_t)$ (nats) are extracted from a single teacher-forced forward pass (`output_logits`), decoupling true uncertainty from decoder penalties.
- **Global Pooled BM25 Corpus:** Wikipedia entity passages across split questions are pooled into one BM25 index (top-$k=3$ passages retrieved using the question alone, `Recall@3 = 95.6%`, eliminating retriever variance across decoders).

---

## 2. Defect Remediation & Amended Execution (`5ffc461`)

As documented in Section 9 of [`PROTOCOL.md`](PROTOCOL.md), an initial 1–2 Dec test run (`7bf6eae`) failed Contrastive Search when `transformers-community/contrastive-search` (pinned `ca11c72`) raised `ValueError` on `transformers 5.20.2`/`5.24.1` and fell back to `src/contrastive.py`, where shared `DynamicCache` mutation corrupted all 1,000 Contrastive Search outputs into repeated `<` tokens. That invalidated Table 1/2 Contrastive rows and all of Table 3, creating a spurious $-8.01\%$ copy-penalty artifact.

In `aa085ac`/`5ffc461`, the broken revision pin and silent fallback were removed (`CONTRASTIVE_IMPL="hub"` mandatory, `transformers==5.20.2`), dev thresholds were recalibrated, and the full experiment ran cleanly on 2 Dec 2026 (`RTX 4090 Laptop GPU 16 GB`, Windows) with `0/1,000` corrupt outputs.

---

## 3. Main Results (`5ffc461`)

### 3.1 Dev Calibration ($N = 500$)

- **Greedy @ 40% Reference:** $\tau_{\text{fixed}} = 2.2122$ nats ($95\%$ CI $[2.0362, 2.4054]$).
- **Per-Decoder $\tau @ 40\%$:** Beam Search $2.1147$ $[1.9359, 2.2795]$; Contrastive Search $2.1414$ $[1.9696, 2.3336]$; Nucleus (3 seeds) $2.2463$ $[2.1229, 2.3388]$.
- **Dev Trigger Concordance (Cohen's $\kappa$ vs Greedy @ 40%):** Beam $0.8083$, Contrastive $0.8583$, Nucleus $0.7963$.
- **Teacher-Forced Control (Identical Greedy Drafts):** Raw scoring yields mean max-entropy $2.2592$ nats ($40.0\%$ triggers); Contrastive penalty-adjusted logits yield $2.4836$ nats ($47.4\%$ triggers, $+7.4\%$ artificial inflation).

### 3.2 Held-Out Test Set ($N = 1{,}000$)

**Table 1 — Fixed Threshold ($\tau_{\text{fixed}} = 2.2122$):**
- Greedy: `41.8%` rate, `0.6396` F1, `0.5540` EM
- Beam Search: `39.5%` rate, `0.6268` F1, `0.5250` EM
- Contrastive Search: `38.6%` rate, `0.6394` F1, `0.5610` EM
- Nucleus Sampling (3 seeds): `43.1% (±0.4%)` rate, `0.6347` F1, `0.5487` EM

**Table 2 — Matched Retrieval Rate (~40%, Margin $\pm 0.025$ F1):**
- Greedy ($\tau=2.2122$, `41.8%`): `0.6396` F1 (ref)
- Beam Search ($\tau=2.1147$, `42.1%`): `0.6334` F1 ($\Delta = -0.0062$ $[-0.021, +0.007]$, $p = 0.432$) — **Equivalent**
- Contrastive Search ($\tau=2.1414$, `39.7%`): `0.6424` F1 ($\Delta = +0.0027$ $[-0.011, +0.015]$, $p = 0.694$) — **Equivalent**
- Nucleus Sampling ($\tau=2.2463$, `42.2%`): `0.6334` F1 ($\Delta = -0.0062$ $[-0.018, +0.005]$, $p = 0.294$) — **Equivalent**

**Table 3 — Answer Decoder Context Copy Penalty ($N = 418$ Triggered Questions):**
- Greedy: `0.5298` F1, `0.4163` EM, `0.2535` 3-gram copy rate
- Contrastive Search: `0.5449` F1, `0.4234` EM, `0.2382` 3-gram copy rate
- Result: $\Delta\text{CopyRate}_3 = -0.0154$ $[-0.0354, +0.0082]$, $p = 0.202$ (**NOT confirmed** against pre-registered $\Delta < -0.05$ threshold).

**Table 4 — Baselines ($N = 1{,}000$):**
- No Retrieval: `0.5443` F1 (`0.4570` EM)
- Random Trigger (~40%, actual `37.4%`): `0.5860` F1 (`0.4940` EM)
- Always Retrieve (`100%`): `0.6652` F1 (`0.5750` EM, `95.6%` Recall@3)
- Oracle: `0.7457` F1 (`0.6570` EM)

---

## 4. Limitations & Protocol Deviations

1. **4-Bit NF4 Quantisation:** Unquantized FP16/BF16 exceeds 16 GB VRAM without CPU offloading; 4-bit NF4 was used, violating the unquantized reporting rule in `EXECUTION_PLAN.md` and requiring a 24 GB FP16 replication.
2. **Double Test Execution:** Test set was executed a second time at `5ffc461` after remediating the `DynamicCache` fallback bug that corrupted the 1–2 Dec run.
3. **Unpinned Hub Contrastive Revision:** `CONTRASTIVE_HUB_REVISION` in `src/decoders.py` was not passed to `generate()`; the run used live Hub `transformers-community/contrastive-search`. Local fallback in `src/contrastive.py` still exhibits a secondary real-model degradation and remains disabled.
4. **Dataset Scope:** Evaluated on TriviaQA only; `2WikiMultihopQA` and `HotpotQA` remain pending.
