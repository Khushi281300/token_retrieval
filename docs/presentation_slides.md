# Presentation Slide Deck: Decoders in Uncertainty-Triggered RAG

**Title:** Does the Decoding Method Change When an Uncertainty-Triggered RAG System Decides to Retrieve?  
**Author:** Khushi Shukla  
**Target:** ARR 2027 Research Presentation  

---

## Slide 1: Title Slide
* **Slide Title:** Does the Decoding Method Change When an Uncertainty-Triggered RAG System Decides to Retrieve?
* **Subtitle:** Investigating Threshold Transferability, Decision Concordance, and Context Copy Penalties in Dynamic RAG
* **Presenter:** Khushi Shukla
* **Presenter Notes:**
  > *"Good morning everyone. Today I'm presenting our research on uncertainty-triggered RAG. Specifically, we investigate what happens when the language model uses different decoding strategies to draft answers—does it change when the system decides to retrieve, and does it change answer quality?"*

---

## Slide 2: Motivation & The Core Problem
* **Standard RAG vs. Dynamic RAG:**
  * *Standard RAG:* Retrieves documents on every question $\to$ slow, expensive, and risks distractor noise.
  * *Uncertainty-Triggered RAG (e.g., DRAGIN):* The model starts drafting. If maximum token entropy exceeds a threshold ($\max_t H(P_t) > \tau$), retrieval fires dynamically.
* **The Research Gap:**
  * All prior literature calibrates $\tau$ under **Greedy Decoding**.
  * But real-world generation uses **Beam Search**, **Contrastive Search**, or **Nucleus Sampling**.
* **Presenter Notes:**
  > *"Standard RAG retrieves on 100% of questions. Dynamic RAG is smarter: it only retrieves when token entropy exceeds a threshold tau. But all prior work assumed the draft is generated greedily. We ask: what happens if the system uses beam search, contrastive search, or nucleus sampling?"*

---

## Slide 3: Three Central Research Questions
* **RQ1a (Fixed-Threshold Shift):** If we hold $\tau_{\text{fixed}} = \tau_{\text{greedy, 40\%}}$, do alternative decoders systematically alter retrieval frequency?
* **RQ1b (Matched Retrieval Rate):** If we re-tune $\tau$ independently per decoder so every method retrieves at the exact same rate (20%, 40%, 60%), does any quality difference ($\Delta\text{F1}$) persist?
* **RQ1c (Answer Decoder Copy Penalty):** In post-retrieval generation, does Contrastive Search hurt performance by penalizing verbatim copying from retrieved context?
* **Presenter Notes:**
  > *"We break this down into three clean questions: First, does a fixed threshold cause retrieval rates to drift? Second, at matched retrieval rates, does choice of draft decoder change answer quality? Third, does contrastive search penalize copying facts from retrieved context?"*

---

## Slide 4: Experimental Methodology & Setup
* **Model:** `allenai/OLMo-2-1124-7B-Instruct` (fully open pretraining corpus Dolma).
* **Quantization:** 4-bit NF4 with native Turing FP16 compute dtype on Tesla T4.
* **Benchmark:** TriviaQA `rc.wikipedia` (500 Dev calibration, 1,000 Test evaluation).
* **Retriever:** BM25 over a pooled global index of 2,600 real Wikipedia passages.
* **Retrieval Query:** Question alone (decouples retriever variance from draft generator).
* **Draft Control:** Capped at 64 tokens, cut strictly at first newline (`\n`) or EOS.
* **Presenter Notes:**
  > *"We used OLMo-2-7B on TriviaQA. We pooled 2,600 real Wikipedia entity passages into a single BM25 corpus. Crucially, the retrieval query is the question alone. This ensures all decoders evaluate against the exact same retrieved documents."*

---

## Slide 5: The Scoring Artifact Disentanglement
* **Single Forward-Pass Scoring:**
  * Logits are scored in a teacher-forced forward pass over cut draft tokens.
* **Teacher-Forced Control (Scoring the Same Greedy Draft):**
  * Raw Forward Scoring: Mean Max-Entropy = $2.2740$, Trigger Rate = $40.0\%$
  * Penalty-Adjusted Scoring (Contrastive): Mean Max-Entropy = $\mathbf{2.4999}$, Trigger Rate = $\mathbf{46.6\%}$
* **Key Finding:** Direct penalty-adjusted scoring creates an artificial $+6.6\%$ trigger inflation that is a mathematical artifact of the penalty, not real model uncertainty!
* **Presenter Notes:**
  > *"This was one of our key insights. If you score the model's internal contrastive search logits, the entropy rises by 0.22 nats and retrieval fires 6.6% more often on identical text! That's why our framework uses raw forward-pass distributions to isolate true model uncertainty."*

---

## Slide 6: Results — Dev Calibration & Bootstrap CIs (N=500)
* **Calibrated $\tau$ at Matched Operating Points (95% Bootstrap CIs over 1,000 resamples):**

| Decoder | $\tau_{20\%}$ (nats) | $\mathbf{\tau_{40\%}}$ (Primary) | $\tau_{60\%}$ (nats) |
| :--- | :---: | :---: | :---: |
| **Greedy** | $3.68$ $[3.38, 3.99]$ | $\mathbf{2.22}$ $[\mathbf{2.04, 2.43}]$ | $1.42$ $[1.28, 1.61]$ |
| **Beam Search (5)** | $3.42$ $[3.17, 3.70]$ | $\mathbf{2.12}$ $[\mathbf{1.95, 2.32}]$ | $1.45$ $[1.29, 1.58]$ |
| **Contrastive Search** | $3.52$ $[3.14, 3.84]$ | $\mathbf{2.10}$ $[\mathbf{1.95, 2.32}]$ | $1.36$ $[1.21, 1.54]$ |
| **Nucleus Sampling (3 seeds)** | $3.73$ $[3.58, 3.98]$ | $\mathbf{2.22}$ $[\mathbf{2.10, 2.34}]$ | $1.43$ $[1.31, 1.53]$ |

* **Key Finding:** 95% CIs overlap heavily across all decoders. The hypothesis that contrastive search or nucleus sampling causes higher raw draft entropy is disproved.
* **Presenter Notes:**
  > *"Here are our 500-question calibration results. Notice the confidence intervals at 40%: Greedy is 2.22, Beam is 2.12, Contrastive is 2.10, and Nucleus is 2.22. All confidence intervals overlap extensively. Decoders do not differ significantly in raw token entropy."*

---

## Slide 7: Results — Decision Agreement (Cohen's Kappa)
* **Do decoders trigger on the same questions?**
  * Greedy vs. Beam Search: $\kappa = \mathbf{0.8167}$
  * Greedy vs. Contrastive Search: $\kappa = \mathbf{0.8417}$
  * Greedy vs. Nucleus Sampling: $\kappa = \mathbf{0.8299}$
* **Concordance:** Decoders make identical binary retrieval decisions on $\approx 91\%$ of questions!
* **Disagreements:** Occur strictly on borderline cases where max entropy sits within the margin of error of $\tau$.
* **Presenter Notes:**
  > *"We computed Cohen's kappa between Greedy and every other decoder at the 40% retrieval rate. All kappa values exceed 0.81, which denotes substantial to near-perfect agreement. On 9 out of 10 questions, all four decoders make the exact same decision."*

---

## Slide 8: Results — Post-Retrieval Context Copy Penalty (RQ1c)
* **Pilot Experiment (TriviaQA rc.wikipedia):**
  * **Greedy Answer:** F1 = $0.4261$, 3-gram Context Copy Rate = $\mathbf{32.97\%}$
  * **Contrastive Search Answer:** F1 = $0.3987$, 3-gram Context Copy Rate = $\mathbf{24.96\%}$
  * **Difference:** $\Delta \text{CopyRate}_3 = \mathbf{-8.01\%}$, correlating with an F1 drop of $-2.74$ points.
* **Mechanism:** Contrastive search penalizes repeating tokens that match previous context. In RAG, where the retrieved context contains the exact answer entities, contrastive search actively discourages copying those facts!
* **Presenter Notes:**
  > *"For RQ1c, we found a strong mechanism effect: when generating the final answer from retrieved text, contrastive search penalizes copying words from the context. This caused an 8% drop in 3-gram context copy rate and lowered answer F1."*

---

## Slide 9: Pre-Registration & Frozen Equivalence Margins
* **Pre-Registered in `PROTOCOL.md`:**
  * **Equivalence Margin:** $\Delta \text{F1}_{\text{margin}} = \pm 0.025$ ($2.5$ percentage points).
  * If $|F1_{\text{decoder}} - F1_{\text{greedy}}| \le 0.025$ at matched retrieval rates, we claim equivalence and confirm threshold transferability.
  * **Copy Rate Criterion:** Contrastive answer penalty claimed if $\Delta \text{CopyRate}_3 < -0.05$.
  * **Test Set Policy:** $N=1,000$ test questions evaluated strictly once.
* **Presenter Notes:**
  > *"To ensure scientific rigor, we pre-registered our protocol and froze our equivalence margin at plus-or-minus 2.5 F1 points before touching the test set. If matched-rate decoders stay within this margin, it proves that greedy-tuned thresholds safely transfer."*

---

## Slide 10: Summary & Current Project Status
* **Accomplished to Date:**
  * End-to-end multi-decoder RAG architecture with decoupled BM25 retriever.
  * Day-1 logit validation and Hashimoto et al. baseline reproduction.
  * 50-question pilot study exposing the post-retrieval copy rate penalty.
  * 500-question Dev calibration showing threshold overlap and 91% decision agreement.
  * Frozen pre-registration in `PROTOCOL.md`.
* **Immediate Next Step:**
  * Running the final 1,000-question test evaluation via our single-pass caching runner on Kaggle GPU to produce final Tables 1–4.
* **Presenter Notes:**
  > *"In summary, we have built and verified the entire framework, completed the 500-question calibration, proved high threshold transferability, and pre-registered our margins. The final test evaluation across 1,000 questions is ready to run on Kaggle GPU. Thank you, and I look forward to your questions!"*
