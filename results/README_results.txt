token_retrieval - full run results after the contrastive-search fix (local RTX 4090 GPU run)
=========================================================================================

Run
- Started 2 Dec 2026 15:43, finished 22:19 (local). Exit code 0.
- Phase 1: dev calibration on 500 questions. Phase 2/3: test on 1,000 questions.
- Command (run via a session-cached Hub loader wrapper, see "Deviations"):
  scripts/run_experiments.py --model allenai/OLMo-2-1124-7B-Instruct --dataset trivia_qa
  --num_dev 500 --num_test 1000 --max_draft_tokens 64 --max_answer_tokens 32
  --score_type raw --unit nats --load_in_4bit --output_dir runs
- Code: commit 5ffc461bb6eb5b8043bfb04b6d82d0d1962b8d59, no local changes to repo files.
- Precision: 4-bit (bitsandbytes nf4, double quant, float16 compute).
- Thresholds: recalibrated in this run (runs/dev_calibration_latest.json). The old
  configs/dev_calibrated_taus.json was NOT used.
- Environment: transformers 5.20.2, torch 2.14.1+cu130, accelerate 1.16.0, bitsandbytes 0.50.2,
  datasets 5.2.0, Python 3.15, Windows, RTX 4090 Laptop GPU (16 GB).

Contrastive search in this run
- Implementation: Hugging Face Hub "transformers-community/contrastive-search" for all 1,000
  test questions (every record has contrastive_impl = hub).
- Checked: 0 of 1,000 contrastive drafts or answers contain the "<<<<" garbage seen before.
- top_k is honoured: with top_k=1 the Hub implementation reproduces greedy exactly.
- The Hub revision is NOT pinned: decoders.py defines CONTRASTIVE_HUB_REVISION but does not pass
  it to generate(), so the latest Hub code was used.

Results (N = 1,000 test questions, answer decoder = greedy unless stated)

  Table 1, fixed threshold tau = 2.2122
  Draft decoder       Retrieval rate   F1       EM
  greedy              41.8%            0.6396   0.5540
  beam_search         39.5%            0.6268   0.5250
  contrastive_search  38.6%            0.6394   0.5610
  nucleus_sampling    43.1% (+/-0.4)   0.6347   0.5487

  Table 2, matched retrieval rate (target 40%, equivalence margin +/-0.025)
  Draft decoder       tau      Rate    F1       dF1 vs greedy (95% CI, p)
  greedy              2.2122   41.8%   0.6396   reference
  beam_search         2.1147   42.1%   0.6334   -0.0062 [-0.021, +0.007] p=0.432  equivalent
  contrastive_search  2.1414   39.7%   0.6424   +0.0027 [-0.011, +0.015] p=0.694  equivalent
  nucleus_sampling    2.2463   42.2%   0.6334   -0.0062 [-0.018, +0.005] p=0.294  equivalent

  Table 3, answer decoder copy penalty (418 questions where greedy draft triggered retrieval)
  Answer decoder      F1       EM       Copy rate (3-gram)
  greedy              0.5298   0.4163   0.2535
  contrastive_search  0.5449   0.4234   0.2382
  dCopyRate = -0.0154 [-0.0354, +0.0082], p = 0.202. Criterion (d < -0.05): NOT CONFIRMED.

  Table 4, baselines
  no_retrieval       F1 0.5443  EM 0.4570
  random_trigger_40  F1 0.5860  EM 0.4940  (rate 37.4%)
  always_retrieve    F1 0.6652  EM 0.5750
  oracle             F1 0.7457  EM 0.6570

This replaces the earlier zip (token_retrieval_results_olmo7b_4bit.zip, run of 1-2 Dec).
In that run contrastive search was broken, and its "copy penalty CONFIRMED" result was an
artefact. Greedy, beam, nucleus and baseline numbers are very close between the two runs.

Deviations and things to know
1. Launcher. The run used a session-cached Hub custom_generate wrapper instead of calling the script directly.
   Reason: with custom_generate, transformers contacts the Hub on every contrastive generate()
   call; one dropped request ("WinError 10054") aborted an earlier attempt after 1h40. The
   launcher loads the Hub generate function once (with retries) and reuses it. It does not
   change the implementation and never falls back. Consider doing the same inside the repo.
2. Local fallback still broken. With the deepcopy fix, src/contrastive.py still outputs
   "Otto von Behagen<<<<" on the real 7B model (it matched a reference on a tiny random model,
   so there is a second bug, possibly half-precision overflow when normalising hidden states).
   It was not used in this run. Do not use CONTRASTIVE_IMPL=local until it is fixed.
3. Second test-set execution. PROTOCOL.md says the test set is executed once; this is a rerun
   after the code defect. The first (invalid for contrastive) run was on 1-2 Dec.
4. Contrastive at alpha 0.6 sometimes replaces a near-certain token mid-word
   (e.g. "Otto von BismarCOCK"). Looks like real contrastive behaviour, not a bug.
5. FP16 was not run: it does not fit a 16 GB GPU (model is partly offloaded to CPU).

Files
- full_experiment_20261202_154352.json      summary tables
- experiment_records_20261202_154352.jsonl  per-item records
- test_cache_5ffc461.jsonl                  per-question drafts and answers (all decoders)
- dev_calibration_latest.json               thresholds calibrated in this run
- run_log.txt                               console log (setup, checks, rehearsals, full run,
                                            including the two failed attempts before it)
