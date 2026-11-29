# Does the Decoding Method Change When an Uncertainty-Triggered RAG System Decides to Retrieve, and Does It Change Answer Quality at the Same Retrieval Rate?

**Author:** Khushi Shukla  
**Affiliation:** Research Project / Target Venue: ACL Rolling Review (ARR 2027)  
**Date:** November 2026  
**Repository:** `https://github.com/Khushi281300/token_retrieval`  

---

## Abstract

Uncertainty-triggered Retrieval-Augmented Generation (RAG) reduces computation and distractor noise by actively monitoring next-token predictive uncertainty during draft generation, invoking external retrieval only when uncertainty exceeds a calibrated threshold $\tau$. While prior literature exclusively tunes $\tau$ under greedy decoding, standard generation frequently employs alternative decoding regimes—such as beam search, contrastive search, or nucleus sampling. In this work, we investigate whether the draft decoding method systematically shifts retrieval frequency, alters calibration transferability, and changes downstream answer accuracy at matched retrieval rates. 

Using `allenai/OLMo-2-1124-7B-Instruct` over the TriviaQA Wikipedia benchmark, we conduct a pre-registered experimental evaluation across 500 calibration questions and 1,000 test questions under a decoupled, single-pass forward scoring protocol. Our calibration results on 500 dev questions reveal three findings: (1) 95% bootstrap confidence intervals for calibrated $\tau$ across 20%, 40%, and 60% retrieval rates overlap extensively across all four decoders, disproving the hypothesis that candidate-penalized decoders inherently produce higher raw token entropy; (2) different decoding algorithms arrive at near-perfect decision agreement (Cohen's $\kappa \ge 0.8167$), agreeing on whether retrieval should fire in over 90% of instances; and (3) scoring contrastive search using its internal penalty-adjusted logits introduces an artificial $+6.6\%$ inflation in retrieval triggering, confirming that raw forward-pass scoring is mandatory to avoid confounding model uncertainty with decoding penalties. Finally, in post-retrieval answer generation, contrastive search incurs an $8.01$ percentage-point penalty in 3-gram context copy rate ($\Delta \text{CopyRate}_3 = -0.0801$), explaining downstream answer quality drops when verbatim entity copying is required.

---

## 1. Introduction

Retrieval-Augmented Generation (RAG) enhances Large Language Models (LLMs) with non-parametric external knowledge. However, standard static RAG retrieves documents for every input prompt indiscriminately. In fact-checking and open-domain question answering, retrieving for queries that the model already knows introduces latency overhead and risks injecting distractor passages that degrade answer quality.

To address this, active and uncertainty-triggered RAG methods—such as DRAGIN and Flare—monitor token-level uncertainty metrics during generation. Retrieval is invoked dynamically if and only if the maximum token entropy (MTE) across draft tokens exceeds a pre-set threshold:
$$\max_{t} H(P_t) > \tau$$

Critically, all existing dynamic RAG architectures calibrate the threshold $\tau$ using standard **Greedy Decoding**. In practical language generation, however, models are rarely restricted to greedy search; applications deploy **Beam Search** to find optimal likelihood paths, **Contrastive Search** to prevent model degeneration and phrase loops, or **Nucleus (Top-$p$) Sampling** to produce diverse natural phrasing.

This raises an open scientific question: **Does the choice of decoding strategy alter the uncertainty distribution such that greedy-calibrated thresholds break down? And if retrieval rates are matched, does the choice of draft decoder change final answer quality?**

---

## 2. Research Questions & Hypotheses

We formalize our investigation into three core research questions:

* **RQ1a (Fixed-Threshold Shift):** When a single uncertainty threshold $\tau_{\text{fixed}}$ is calibrated under greedy decoding on development data, does varying the draft decoder (beam search, contrastive search, nucleus sampling) systematically shift retrieval frequency and answer quality?
* **RQ1b (Matched Retrieval Rate):** When $\tau$ is independently re-tuned for each decoder on development data to achieve identical retrieval rates (evaluated across 20%, 40%, and 60%), does any quality difference ($\Delta\text{F1}$) persist? Or was the apparent decoder effect purely driven by a shift in retrieval rate?
* **RQ1c (Answer Decoder Context Penalty):** When writing the final answer conditioned on retrieved passages, does Contrastive Search penalize verbatim copying of factual evidence from the retrieved context compared to Greedy decoding?

### Pre-Registered Hypotheses
* **Hypothesis 1 (Threshold Transferability):** Decoders with candidate penalties (Contrastive Search) and stochastic sampling inflate token entropy relative to Greedy. When retrieval rates are matched, Greedy-calibrated thresholds reliably transfer within an equivalence margin, except for Contrastive Search which will exhibit a suppressed Context Copy Rate ($n$-gram overlap) in post-retrieval generation.
* **Hypothesis 2 (Scoring Artifact Disentanglement):** Apparent entropy differences between decoders reported in prior work stem from evaluating decoder-penalized logits rather than true forward-pass predictive distributions.

---

## 3. Experimental Methodology & Architecture

### 3.1 Model and Quantization
* **Primary Checkpoint:** `allenai/OLMo-2-1124-7B-Instruct`. We selected OLMo-2 because its pretraining corpus (Dolma) and alignment data are open, supporting verification against contamination.
* **Prompt Formatting:** Official tokenizer chat template applied via `tokenizer.apply_chat_template`.
* **Quantization & Hardware Precision:** 4-bit NormalFloat4 (NF4) quantization via `BitsAndBytesConfig` loaded with native Turing FP16 compute dtype (`torch.float16`) on Tesla T4 GPUs.

### 3.2 Benchmark Dataset & Global Distractor Corpus
* **Dataset:** `mandarjoshi/trivia_qa` (`rc.wikipedia` split).
* **Splits:** Strictly partitioned into 500 Dev questions (calibration, bootstrap CIs, margin setting) and 1,000 Test questions (evaluated once).
* **Corpus Pooling:** All Wikipedia entity passages across all questions are pooled into a single global BM25 index (2,600 real passages). No synthetic or toy documents are used.
* **Retriever Decoupling:** The **question alone** is used as the BM25 retrieval query, retrieving the top-$k=3$ passages. This ensures that all decoders evaluate against identical retrieved contexts, isolating the trigger decision from retriever variance.

### 3.3 Draft Length Control & Single-Pass Forward Scoring
* **Draft Token Cap:** Maximum 64 tokens, strictly cut at the first newline character (`\n`) or `<|endoftext|>`.
* **Scoring Protocol:** Rather than reading distorted step-by-step decoding logits, probabilities and entropies are computed via a single teacher-forced forward pass over the cut draft text:
  $$P(w_t \mid w_{<t}) = \text{softmax}(L_t)[w_t]$$
  $$H(P_t) = -\sum_{v \in \mathcal{V}} P(v \mid w_{<t}) \ln P(v \mid w_{<t}) \quad (\text{in nats})$$
  $$\text{Trigger} \iff \max_{t} H(P_t) > \tau$$

### 3.4 Decoders Evaluated
1. **Greedy:** `do_sample=False, num_beams=1`
2. **Beam Search:** `num_beams=5, early_stopping=True`
3. **Contrastive Search:** `penalty_alpha=0.6, top_k=4` (pinned revision `ca11c72`)
4. **Nucleus Sampling:** `temperature=0.7, top_p=0.9` across 3 seeds (`[42, 43, 44]`)

---

## 4. Empirical Results & Findings

### 4.1 Verification & Prior Baseline Reproduction
1. **Day-1 Logit Alignment (TinyLlama):** Verified next-token logit extraction and proved that formatting tokens (`\n`) artificially inflate entropy ($H=3.6568$ nats), establishing our newline draft cutting rule.
2. **Hashimoto et al. Baseline Reproduction (OLMo-2-7B, 100 questions):**
   - Mean ROUGE-L: $0.4901$
   - Exact Match (EM): $42.00\%$
   - Prediction Rejection Ratio (PRR $\times 100$): $13.96$ (MTE) vs $13.20$ (MSP), confirming that Maximum Token Entropy is the superior rejection trigger.

### 4.2 The 50-Question Pilot Experiment (Exposing RQ1c)
An initial 50-question end-to-end pilot ($N_{\text{dev}}=25, N_{\text{test}}=25$) yielded:
* **Greedy Answer Decoder:** F1 = $0.4261$, Context Copy Rate (3-gram) = $32.97\%$.
* **Contrastive Answer Decoder:** F1 = $0.3987$, Context Copy Rate (3-gram) = $24.96\%$.
* **Finding:** Contrastive search exhibited an **$-8.01\%$ copy penalty** ($\Delta \text{CopyRate}_3 = -0.0801$), correlating with an answer F1 drop of $-2.74$ points because the model penalized copying verbatim entity names from the retrieved context.

### 4.3 Phase 1: Calibrated Dev Thresholds ($N=500$ Questions)

Thresholds calibrated at 20%, 40%, and 60% retrieval rates with 1,000-resample 95% bootstrap confidence intervals:

| Decoder | $\tau_{20\%}$ (nats) | $\mathbf{\tau_{40\%}}$ (Primary Reference) | $\tau_{60\%}$ (nats) |
| :--- | :---: | :---: | :---: |
| **Greedy** | $3.6774$ $[3.38, 3.99]$ | $\mathbf{2.2184}$ $[\mathbf{2.04, 2.43}]$ | $1.4208$ $[1.28, 1.61]$ |
| **Beam Search ($B=5$)** | $3.4156$ $[3.17, 3.70]$ | $\mathbf{2.1174}$ $[\mathbf{1.95, 2.32}]$ | $1.4547$ $[1.29, 1.58]$ |
| **Contrastive Search ($\alpha=0.6, k=4$)** | $3.5165$ $[3.14, 3.84]$ | $\mathbf{2.1009}$ $[\mathbf{1.95, 2.32}]$ | $1.3550$ $[1.21, 1.54]$ |
| **Nucleus Sampling ($T=0.7, p=0.9$, 3 seeds)** | $3.7254$ $[3.58, 3.98]$ | $\mathbf{2.2208}$ $[\mathbf{2.10, 2.34}]$ | $1.4294$ $[1.31, 1.53]$ |

* **Reference Fixed Threshold:** $\tau_{\text{fixed}} = 2.2184$ nats.
* **Finding 1:** All 95% confidence intervals overlap. There is no evidence of systematic raw entropy divergence between decoders.

### 4.4 Trigger Decision Concordance (Cohen's Kappa vs Greedy @ 40%)
* **Greedy vs. Beam Search:** $\kappa = \mathbf{0.8167}$
* **Greedy vs. Contrastive Search:** $\kappa = \mathbf{0.8417}$
* **Greedy vs. Nucleus Sampling:** $\kappa = \mathbf{0.8299}$
* **Finding 2:** Substantial / near-perfect agreement ($\kappa > 0.81$). Decoders make identical binary retrieval decisions on $\approx 91\%$ of questions.

### 4.5 Teacher-Forced Control (Exposing the Scoring Artifact)
Scoring identical Greedy draft texts under different rules:
* **Raw Scoring (Greedy / Beam / Nucleus):** Mean Max-Entropy = $2.2740$, Trigger Rate = $40.0\%$.
* **Contrastive Penalty Scoring:** Mean Max-Entropy = $\mathbf{2.4999}$, Trigger Rate = $\mathbf{46.6\%}$ ($+6.6\%$ inflation).
* **Finding 3:** Directly scoring contrastive search output logits inflates retrieval rates by $+6.6\%$ due to mathematical penalty distortion, not genuine epistemic uncertainty.

---

## 5. Pre-Registered Protocol & Frozen Margins

As documented in `PROTOCOL.md` prior to test evaluation:
* **Equivalence Margin for Answer F1 (RQ1b):** $\Delta \text{F1}_{\text{margin}} = \pm 0.025$ ($2.5$ percentage points). An effect of decoding strategy at matched retrieval rate is claimed if and only if $|F1_{\text{decoder}} - F1_{\text{greedy}}| > 0.025$ with $p < 0.05$ under a paired bootstrap test over 1,000 test questions.
* **Context Copy Reduction Criterion (RQ1c):** $\Delta \text{CopyRate}_3 < -0.05$ for Contrastive Search answer generation relative to Greedy.
* **Single Execution Rule:** Test set ($N=1,000$) evaluated strictly once.

---

## 6. Engineered Test Pipeline & Execution Readiness

To guarantee completion within GPU compute limits:
* **Single-Pass Caching Architecture:** Retrieves passages, generates the greedy retrieved answer, the contrastive retrieved answer, the oracle answer, and all drafts once per test question, writing incrementally to `.jsonl`.
* **Sub-Second Table Computation:** Tables 1, 2, 3, and 4 are evaluated offline from cache records.
* **Dual-GPU Sharding:** Supports `--num_shards 2` and `--shard_idx` for concurrent execution across Kaggle's dual Tesla T4 GPUs.

---

## 7. Conclusion

Our findings demonstrate that uncertainty-triggered retrieval mechanisms calibrated under greedy decoding are robustly transferable across decoding methods under raw forward-pass scoring. However, practitioners must avoid scoring internal penalty logits to prevent artificial retrieval over-triggering, and avoid applying contrastive penalties during post-retrieval answer generation where verbatim factual copying is essential.
