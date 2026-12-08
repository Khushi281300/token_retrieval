# Literature Survey: Reliable Agents, Uncertainty-Triggered Retrieval, and Decoding Interventions

**Scope:** 30 Core Papers (2022–2026) · Grouped by Architecture Role  
**Companion Table:** [`papers.md`](papers.md) · **Downloaded Archive:** [`papers/`](papers/)

---

## 1. Introduction: Three Problems Behind Unreliable Agents

Recent Large Language Model (LLM) agents score above 90% on isolated code-generation puzzles yet fail dramatically when deployed on open-ended software repositories, multi-step research pipelines, or live interactive environments. Across the 30 surveyed works in this literature review, three structural failure modes repeatedly emerge—corresponding directly to the motivating synthesis from Slide 2 of the project deck:

1. **Agents fail on real repositories and complex tasks, and existing evaluation misses where (`< 2%` solved; `14.2%` localization; `36.9%` silent errors):** On real GitHub bug fixing in **SWE-bench [4]**, frontier models such as Claude-2 and GPT-4 resolve fewer than 2% of 2,294 issues (`1.96%` and `1.31%`). Even when agent teams produce a valid final answer, **TELBench / DRIFT [9]** reveals that `36.9%` of *successful* deep-research runs hide intermediate error spans. Worse, when multi-agent pipelines fail, **Who&When [6]** shows automated diagnostic methods locate the decisive failing step only `14.2%` of the time.
2. **Retrieval is wasteful—firing too often or at hidden compute cost (`55–80` LM calls per query):** Always-retrieving RAG injects distractor passages and high latency on queries an LLM already knows, while complex "self-knowledge" adaptive pipelines can conceal extreme inference overhead. **Moskvoretskii et al. [28]** show across 35 methods that pipelines like *Rowen-Hybrid* silently consume `55–80` language-model calls per query while achieving accuracy comparable to simple uncertainty checks needing `1–2` calls.
3. **Answers and edits remain ungrounded:** Even when retrieval fires, models routinely ignore external context, invent non-existent APIs, drift across long contexts, or enter repetitive token loops [4, 29, 30]. Meanwhile, instruction tuning sharpens probability distributions in ways that alter both uncertainty calibration [18, 23] and generation quality.

Addressing these three failures together requires (i) deciding *when* to retrieve via well-calibrated, low-cost uncertainty gates, (ii) decoding *grounded* answers conditioned on retrieved evidence, and (iii) maintaining *observable* execution traces for diagnosis. However, as Section 6 details, no prior work tested whether swapping the decoding algorithm shifts the uncertainty cut-offs or post-retrieval behavior of dynamic RAG systems.

---

## 2. Group 1 — Agents: Loops, Memory, and Real-Repo Bottlenecks (Papers 1–5)

Work on LLM agents evolved rapidly from single-agent think-act cycles to multi-agent societies and real software-engineering sandboxes, exposing a persistent tension between *reasoning flexibility*, *token cost*, and *environment grounding*.

### Single-Agent Grounding vs. Cross-Trial Reflection
**ReAct [1]** and **Reflexion [2]** tackle two complementary time scales of agent execution:
- **Intra-trial grounding (ReAct [1]):** ReAct expands the agent's action space to $\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}$, interleaving verbal reasoning traces (`Thought`) with external tool actions (`Search`, `Lookup`, `Finish`). Because thoughts are continually tested against real tool observations, reasoning hallucinations on HotpotQA drop from `56%` (Chain-of-Thought) to `0%`, and ALFWorld best-trial success reaches `71%` vs `37%` for the BUTLER imitation baseline.
- **Inter-trial verbal learning (Reflexion [2]):** Whereas ReAct resets after an unsuccessful trajectory, Reflexion stores natural-language self-critiques inside an episodic memory buffer without gradient updates, pushing GPT-4 pass@1 on HumanEval to `91.0%`, LeetCode Hard from `7/40` to `15/40`, and ALFWorld from `63%` to `97%`.

**Where they agree and disagree:** Both treat text rather than parameter weights as the substrate for control and feedback. They diverge on *failure attribution*: ReAct assumes noisy observations can be mitigated inside a single episode (yet `23%` of its HotpotQA errors still trace to search noise), whereas Reflexion relies on an explicit post-trial evaluator $E(\tau_i)$; if that evaluator is noisy or uncalibrated, the agent loops unproductively across trials.

### Multi-Agent Societies vs. Real-Repo Complexity
**AutoGen [3]** generalizes ReAct-style execution to multi-agent conversations (`AssistantAgent`, `UserProxyAgent`, `GroupChatManager`), enabling code execution, human-in-the-loop fallback, and dynamic role routing (`69.48%` on MATH Level-5 and `77%` best-of-3 on 3-agent ALFWorld). Yet when **SWE-bench [4]** moved evaluation from synthetic puzzles to `2,294` real GitHub issues across 12 Python repositories checked by Fail-to-Pass and Pass-to-Pass test suites, pass rates collapsed to `< 2%` (`1.96%` Claude-2, `1.31%` GPT-4).

**SWE-agent [5]** diagnosed a major surprise: much of that gap lay not in base model intelligence alone, but in the **Agent-Computer Interface (ACI)**. Replacing raw bash with bounded 100-line file viewers, 50-hit search caps, and a `flake8` syntax guardrail lifted solve rates ~6× to `12.47%` (`18.0%` on SWE-bench Lite). **Agreement across Papers 3–5:** More capable scaffolding reliably helps, yet all three suffer escalating token consumption, multi-turn drift, and unselective repository search whenever the model inspects dozens of files blindly before writing a small edit.

---

## 3. Group 2 — Diagnosis and Reliability: Observability and Real-World Stress (Papers 6–12)

Once agents run for dozens of turns across tools or user interfaces, final binary pass/fail scores cease to measure reliability. Group 2 studies how to pinpoint *where* trajectories fail and why clean benchmarks hide deployment brittleness.

### Finding the Earliest Decisive Error in Text & Multi-Agent Traces (Papers 6–9)
**Who&When [6]** introduces automated agentic failure attribution across `184` annotated logs from 127 agent systems, asking evaluators to name both the responsible agent $i^*$ and the earliest decisive failing step $t^*$. Even frontier models (GPT-4o, o1, DeepSeek-R1) achieve only `53.5%` agent-level accuracy and a sobering `14.2%` step-level accuracy. Three 2026 works attack this bottleneck from complementary angles:

| Paper | Venue | Diagnostic Premise | Primary Signal / Mechanism | Headline Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **Who&When [6]** | ICML 2025 | Pinpoint $(i^*, t^*)$ on output logs | All-at-once / step-by-step / binary search LLM judges | `53.5%` agent, `14.2%` step accuracy |
| **AgenTracer [7]** | ICLR 2026 | Frontier zero-shot judges lack causal contrast | Counterfactual replay + fault injection -> `TracerTraj` + 8B GRPO tracer | `+18.18%` over Gemini-2.5-Pro / Claude-4; MAS `+4.8–14.2%` |
| **TraceElephant [8]** | ACL 2026 | Output-only logs hide true root causes | Full execution observability $(x_t, y_t, o_t, \text{sandbox})$ across `220` traces | Outputs alone leave `≥ 21%` ambiguous; full trace `+76%` rel. (`16%→28%`, `33.3%` w/ replay) |
| **TELBench / DRIFT [9]** | arXiv Jun 2026 | Binary success hides mid-run corruption | Span-level benchmark (`1,000` runs) + claim ledger (`Claim Keeper`, `Support Seeker`, `Dependency Tracer`) | `36.9%` of *successful* runs still contain error spans; `+30 pp` localization gain |

**Agreements and disagreements:** Papers 6–9 unanimously reject final-answer accuracy as an adequate metric. However, **AgenTracer [7]** bets on *learning* a lightweight 8B attribution policy over counterfactual fault injections, whereas **TraceElephant [8]** argues that without *full input/environment logging* (not merely model outputs), no judge—learned or proprietary—can disambiguate at least `21%` of failures. **DRIFT [9]** pushes deeper still: by separating harmless exploratory dead ends from unsupported claims committed into the final answer dependency chain, it exposes latent fragility (`36.9%`) even in passing runs.

### GUI & Real-Network Brittleness (Papers 10–12)
In multimodal GUI and web environments, errors carry physical or irreversible consequences. **Towards Trustworthy GUI Agents [10]** organizes these risks into a three-tier **Execution Gap** (Perceptual DOM-to-UI mismatch, Reasoning misalignment, Interaction coordinate drift). **WAREX [11]** breaks the "cleanroom illusion" of deterministic container benchmarks by injecting packet drops, server HTTP 500s, and XSS pop-ups via a network proxy across WebArena, WebVoyager, and REAL, collapsing agent task success by up to `97.3%` (`21×` drop under network faults). Finally, **AGMem [12]** reveals a striking **Visual Clutter Paradox**: prepending raw full-resolution 1080p history screenshots reduces high-level state errors yet *increases* low-level grounding errors by `+8.6 pp` on OSWorld; replacing full frames with tight **action-grounded crops** improves task success by `+33.3%`. Across Papers 8, 11, and 12, a unifying design rule emerges: agents fail silently when starved of clean execution state [8, 11] or flooded with unselective raw context [12].

---

## 4. Group 3 — Uncertainty and Retrieval: When Should an LLM Retrieve? (Papers 13–17, 19–28)

Static RAG retrieves documents at step zero for every query, wasting compute and risking distractor injection when parametric memory already suffices. Group 3 spans foundational uncertainty estimation (UQ), dynamic token-time triggers, hidden-state/trained routers, and rigorous audits of when adaptive retrieval actually helps.

### Foundations of LLM Uncertainty (Papers 13–15)
**Anthropic's "LMs (Mostly) Know What They Know" [13]** establishes that large models (`52B`) can predict whether they know an answer (`P(True)`, `0.12` Brier score on TriviaQA/MMLU), though smaller models and distribution shifts degrade calibration. **Semantic Uncertainty [14]** solves *surface-form competition*—where equivalent answers ("Paris" vs "the French capital") inflate lexical entropy—by clustering $M$ stochastic samples with bidirectional NLI (`+10–14%` AUROC over length-normalized predictive entropy). **SelfCheckGPT [15]** eliminates logit access altogether, measuring cross-sample consistency across $N$ black-box drafts on WikiBio GPT-3 passages (`92.50` AUC-PR with NLI; `93.42` with prompting). While semantic/consistency estimators [14, 15] are accurate, sampling $M$ full sequences per token or sentence is prohibitively expensive for low-latency triggers.

### Single-Pass Dynamic RAG Signals (Papers 16, 17, 20, 21)
To intervene mid-generation cheaply, dynamic RAG retains a single generation stream and replaces *how* the uncertainty signal is extracted (modeled on Slide 15):

| Paper | Venue | Trigger Signal | Core Algorithmic Addition | Headline Result |
| :--- | :--- | :--- | :--- | :--- |
| **FLARE [16]** | EMNLP 2023 | $\min_t P(w_t) < \theta$ on upcoming sentence | Forward-looking tentative generation; masks low-prob tokens to form search query | `+4.5 F1` on 2WikiMultihopQA; far fewer retrievals |
| **DRAGIN [17]** | ACL 2024 | $H(w_i)$ weighted by self-attention $>\eta$ | Stops mid-sentence on high-entropy *content* tokens (`RIND`), builds attention query (`QFS`) | `+3.8%` F1 over FLARE on HotpotQA |
| **TARG [20]** | TMLR 2026 | Top-1/top-2 logit margin $g_t = z_{(1)} - z_{(2)}$ | Cheap $k \approx 20$-token no-context draft; margin beats entropy on aligned LLMs | `70–90%` fewer retrieval calls at `~0.05 s` overhead |
| **ETC [21]** | AAAI 2026 (Oral) | Entropy 1st/2nd difference ($\Delta H, \Delta^2 H$) | Detects rising entropy *acceleration* before errors spread into generated context | Triggers `8.64` tokens earlier than DRAGIN across 6 datasets |

**Where they disagree:** **FLARE [16]** operates at sentence boundaries using minimum token probability, risking late correction inside long spans. **DRAGIN [17]** shifts to real-time sub-sentence entropy gated by attention. **TARG [20]** shows that on modern instruction-tuned models, probability sharpening harms raw entropy compared to logit margins over a short prefix, whereas **ETC [21]** argues static point thresholds of *any* scalar signal lag behind temporal *trends* ($\Delta^2 H$). Crucially, all four evaluate triggers solely under greedy or default sampling without testing decoder invariance.

### Learned Critique, Difficulty Routing, and Internal Representations (Papers 22–26)
Rather than relying on output logits alone, **Self-RAG [25]** fine-tunes LMs to emit explicit reflection tokens (`[Retrieve]`, `[IsREL]`, `[IsSUP]`, `[IsUSE]`) with segment-level beam search (`81.2%` FactScore, `70.3%` citation precision), while **Adaptive-RAG [26]** trains a small `T5` classifier to route queries into No / Single-step / Multi-step IRCoT pipelines (`-53.7%` retrieval steps, `-59.1%` latency on FLAN-T5-XL). Meanwhile, **SEAKR [22]** computes regularized Gram-matrix determinants on middle-layer hidden states (`36.0%` F1 on 2Wiki, `+6.0 pp` over DRAGIN), **CtrlA [23]** steers honesty and confidence directions in representation space (`+8.4%` TruthfulQA), and **SUGAR [24]** uses semantic entropy to pick single- vs multi-step retrieval (`69.25%` TriviaQA acc at `0.77` avg steps, at `~3×` runtime cost).

**Tension:** Trained routers [25, 26] avoid inference-time sampling overhead but require supervised labels and re-training when base models swap; hidden-state probes [22, 23] and multi-sample semantic routing [24] capture meaning better than raw logits yet sacrifice black/grey-box simplicity or add `3×` latency.

### Reality Audits and Corpus-Grounded Alternatives (Papers 19, 27, 28)
Three landmark 2025–2026 papers challenge uncritical enthusiasm for complex adaptive RAG:
- **Moskvoretskii et al. [28]** audit **35** adaptive retrieval methods across **6** datasets and reveal a metric blind spot: papers counted Retrieval Calls (`RC`) while ignoring Language-Model Calls (`LMC`). Complex self-knowledge pipelines like *Rowen-Hybrid* invoke `55–80` LM calls per query—yet simple `1–2` call uncertainty triggers achieve comparable QA accuracy and better self-knowledge calibration.
- **Soudani et al. [27]** establish **5 formal axioms** for RAG uncertainty estimation (relevance, noise invariance, contradiction, sufficiency, faithfulness), proving that *no* existing baseline satisfies all five once retrieved passages enter prompts.
- **QuCo-RAG [19]** sidesteps ill-calibrated LLM logits entirely by querying a **4-trillion-token Infini-gram** index of open pre-training corpora (`OLMo-2`/Dolma) for rare query entities and zero entity co-occurrence, gaining `+5–12 EM` on OLMo-2 (and up to `+14 EM` transferred to closed models).

---

## 5. Group 4 — Decoding: Uncertainty Alignment and Contrastive Constraints (Papers 18, 29, 30)

Decoding turns next-token logits into concrete text, yet Group 3 largely treated the decoder as fixed greedy search. Group 4 reveals that decoding simultaneously shapes uncertainty calibration and post-retrieval faithfulness.

### Contrastive Search & Contrastive Decoding (Papers 29–30)
**Su & Collier [29]** formalize **Contrastive Search**, choosing tokens that balance model probability against maximum hidden-state cosine similarity to prior context:
$$x_t = \arg\max_{v \in V^{(k)}} \left\{ (1 - \alpha)\, p(v \mid x_{<t}) - \alpha \max_{1 \le j \le t-1} s(h_v, h_{x_j}) \right\}.$$
Evaluating `38` models across `16` languages, they disprove the common hypothesis that hidden representations are universally anisotropic (finding extreme anisotropy only in English GPT-2 small/medium at `~0.10`, vs `0.50–0.83` isotropic scores elsewhere) and match human prose quality in `12/16` languages without contrastive fine-tuning (`SimCTG`). However, open-ended prose rewards diversity; when passages are retrieved in RAG, an open question remained whether penalizing hidden-state similarity with earlier context also suppresses copying verbatim factual entity spans.

**Li et al. [30]** introduce **Contrastive Decoding**, contrasting an expert LM against a smaller amateur LM sharing its tokenizer inside a plausibility mask $\mathcal{V}_{\text{head}} = \{v : p_{\text{EXP}}(v) \ge \alpha \max_w p_{\text{EXP}}(w)\}$: optimizing $\log p_{\text{EXP}}(v) - \log p_{\text{AMA}}(v)$ yields `0.94` MAUVE and `2.6×` human preference over nucleus sampling. In grounded code generation, contrasting a 7B coder against a 1.5B amateur offers a mechanism to suppress boilerplate clichés and invented APIs.

### The Alignment Paradox in Uncertainty Estimation (Paper 18)
**Hashimoto et al. [18]** directly connect decoding strategies to uncertainty estimation (PRR on TriviaQA, CoQA, GSM8K) and uncover an **Alignment Paradox**:
- On **unaligned SFT** models, classical **Beam Search** provides the best uncertainty calibration.
- On **preference-aligned (RLHF / DPO)** models, policy sharpening degrades Beam Search calibration, making **Contrastive Search** the strongest UQ estimator overall.
- Conversely, layer-contrast factuality decoders (**DoLa**, **SLED**) distort output distributions and fail badly at uncertainty estimation.

**Disagreement and synthesis:** Hashimoto et al. [18] evaluate open-ended selective QA rejection *without retrieval* and measure PRR on decoder-processed scores or full responses, leaving open what happens inside an active retrieval loop where raw entropy triggers a search and the retrieved documents then condition a second generation step.

---

## 6. Research Gap and Connection to Pilot Findings

Putting Groups 1–4 side by side exposes a clear empirical gap:

> **Across Dynamic/Adaptive RAG (Papers 16, 17, 20, 21, 28) and Decoding-UQ (Papers 18, 29, 30), no prior study tested whether changing the draft decoder shifts uncertainty-trigger thresholds ($\tau$), alters answer quality at matched retrieval rates, or penalizes verbatim factual copying from retrieved passages.**

In coding agents (Papers 4–5), this interaction sits right at the boundary between **Layer 1 (Adaptive Retrieval Gate)** and **Layer 2 (Grounded Decoding)**: if deploying Contrastive Search to curb repetition alters raw token entropy or triggers over-retrieval—or if Contrastive Search refuses to copy retrieved API symbols or entity spans verbatim—naive composition fails.

### What Our Pilot & Held-Out Test (`token_retrieval`, Commit `5ffc461`) Establish
Using `allenai/OLMo-2-1124-7B-Instruct` (4-bit NF4, `float16` compute) on `TriviaQA` (`500` Dev, `1,000` Test, pooled BM25 with `95.6%` Recall@3) under newline-cut single-pass raw forward scoring (`output_logits`), our `5ffc461` run provides three concrete answers:

1. **Raw forward-pass calibration transfers across decoders (RQ1a & RQ1b):** On Dev ($N=500$), 40%-rate thresholds overlap tightly (`Greedy 2.2122`, `Beam 2.1147`, `Contrastive 2.1414`, `Nucleus 2.2463` nats) with $\kappa = 0.80\text{–}0.86$ decision agreement. At matched ~40% retrieval on Test ($N=1,000$), Beam (`0.6334` F1, $p=0.432$), Contrastive (`0.6424` F1, $p=0.694$), and Nucleus (`0.6334` F1, $p=0.294$) all stay well inside the pre-registered $\pm 0.025$ F1 equivalence band relative to Greedy (`0.6396` F1).
2. **Decoder-score confusion is an avoidable artifact:** Evaluating Contrastive Search's penalty-modified `output_scores` on *identical* Greedy drafts inflates triggers from `40.0%` (`2.2592` nats) to `47.4%` (`2.4836` nats). Decoupling raw forward scoring (`output_logits`) eliminates this $+7.4\%$ artifact.
3. **No confirmed copy penalty in Contrastive QA answering (RQ1c):** Across `418` triggered test questions, Contrastive Search achieved `0.5449` F1 (`0.2382` 3-gram copy rate) vs Greedy `0.5298` F1 (`0.2535`), yielding $\Delta\text{CopyRate}_3 = -0.0154$ ($p = 0.202$)—retracting an earlier `e9f7646`/`7bf6eae` apparent copy penalty that traced to a mutated `DynamicCache` bug in local fallback code.

### Open Next Steps Motivated by the Survey
While TriviaQA confirms threshold transferability under 4-bit NF4 on short drafts, closing the full gap toward reliable SWE agents requires: (1) unquantized **FP16/BF16** replication with a pinned Hub contrastive revision, (2) evaluating multi-hop QA (`HotpotQA`, `2WikiMultihopQA`) and fixed-prefix **TARG** logit-margin gates ($g_t = z_{(1)} - z_{(2)}$) on long code drafts (`SWE-bench Lite`), and (3) pairing gated retrieval with dual-model **Contrastive Decoding** (Layer 2) inside a full-trace **Observable Sandbox** (Layer 3).

---

## References (Numbered Index to Surveyed PDFs)

- **[1–5] Agents:** ReAct (`2210.03629`), Reflexion (`2303.11366`), AutoGen (`2308.08155`), SWE-bench (`2310.06770`), SWE-agent (`2405.15793`).
- **[6–12] Diagnosis & Reliability:** Who&When (`2505.00212`), AgenTracer (`2509.03312`), TraceElephant (`2604.22708` / ACL 2026), TELBench/DRIFT (`2606.02060`), Trustworthy GUI (`2503.23434`), WAREX (`2510.03285`), AGMem (`2601.03928`).
- **[13–17, 19–28] Uncertainty & Retrieval:** Kadavath et al. (`2207.05221`), Semantic Uncertainty (`2302.09664`), SelfCheckGPT (`2303.08896`), FLARE (`2305.06983`), DRAGIN (`2403.10081`), QuCo-RAG (`2512.19134`), TARG (`2511.09803`), ETC (`2511.09980`), SeaKR (`2406.19215`), CtrlA (`2405.18727`), SUGAR (`2501.04899`), Self-RAG (`2310.11511`), Adaptive-RAG (`2403.14403`), Soudani et al. (`2505.07459`), Moskvoretskii et al. (`2501.12835`).
- **[18, 29–30] Decoding:** Hashimoto et al. (`2509.16696`), Su & Collier (`2210.14140`), Li et al. (`2210.15097`).
