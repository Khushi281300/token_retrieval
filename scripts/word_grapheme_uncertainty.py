"""
Appendix C Implementation: Word-Level & Grapheme-Normalized Uncertainty.
Computes token-level, word-level, and grapheme-normalized uncertainty metrics
from the smoke test outputs to assess the impact of tokenizer fragmentation.
Satisfies Deliverable 3 of the 13-page execution plan.
"""

import json
import math
import os
import regex
import pandas as pd


from transformers import AutoTokenizer


def compute_graphemes(text: str) -> int:
    return len(regex.findall(r"\X", text))


def analyze_uncertainty(
    json_path: str,
    output_csv: str = "analysis/uncertainty_aggregations.csv"
):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    tokens = data["tokens"]
    answer_text = data["answer"]
    lang = data.get("language", "Unknown")
    model = data.get("model", "Unknown")

    if not tokens:
        print("No tokens found in record.")
        return

    try:
        tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    except Exception:
        tok = None

    # 1. Token-Level Metrics
    n_tokens = len(tokens)
    sum_nll = -sum(t["token_logp"] for t in tokens)
    mean_token_nll = sum_nll / n_tokens
    min_token_prob = min(t["token_prob"] for t in tokens)
    max_token_entropy = max(t["token_entropy"] for t in tokens)

    # 2. Grapheme-Normalized Metrics
    n_graphemes = compute_graphemes(answer_text)
    nats_per_grapheme = sum_nll / n_graphemes if n_graphemes > 0 else 0.0
    bits_per_grapheme = (sum_nll / math.log(2)) / n_graphemes if n_graphemes > 0 else 0.0

    # 3. Word-Level Metrics
    # Map tokens into words based on token prefix (SentencePiece   or GPT2 Ġ)
    words = []
    current_word_tokens = []
    current_word_str = ""

    for i, t in enumerate(tokens):
        t_id = t["token_id"]
        t_str = t["token_str"]
        raw_tok = tok.convert_ids_to_tokens(t_id) if tok else t_str

        is_word_boundary = (
            i > 0 and (
                raw_tok.startswith("\u2581") or
                raw_tok.startswith("\u0120") or
                raw_tok.startswith(" ") or
                t_str.startswith(" ") or
                t_str.startswith("\n") or
                t_id in (29871, 28705)
            )
        )

        if is_word_boundary and current_word_tokens:
            word_txt = current_word_str.strip()
            if word_txt:
                words.append({
                    "word": word_txt,
                    "tokens": current_word_tokens,
                    "word_logp": sum(x["token_logp"] for x in current_word_tokens),
                })
            current_word_tokens = []
            current_word_str = ""

        current_word_tokens.append(t)
        current_word_str += t_str

    if current_word_tokens:
        word_txt = current_word_str.strip()
        if word_txt:
            words.append({
                "word": word_txt,
                "tokens": current_word_tokens,
                "word_logp": sum(x["token_logp"] for x in current_word_tokens),
            })

    # Filter out empty words
    words = [w for w in words if w["word"]]
    n_words = len(words)

    word_nlls = [-w["word_logp"] for w in words]
    word_probs = [math.exp(w["word_logp"]) for w in words]

    mean_word_nll = sum(word_nlls) / n_words if n_words > 0 else 0.0
    min_word_prob = min(word_probs) if word_probs else 0.0
    max_word_nll = max(word_nlls) if word_nlls else 0.0

    summary_rows = [
        {
            "Aggregation Level": "Token-level (Baseline)",
            "Units Count": n_tokens,
            "Mean Uncertainty (NLL)": round(mean_token_nll, 4),
            "Min Probability": round(min_token_prob, 4),
            "Max Uncertainty": f"Max Entropy: {round(max_token_entropy, 4)}",
            "Notes": "Distorted by sub-word fragmentation in Indic scripts"
        },
        {
            "Aggregation Level": "Word-level (Sum log-p)",
            "Units Count": n_words,
            "Mean Uncertainty (NLL)": round(mean_word_nll, 4),
            "Min Probability": round(min_word_prob, 4),
            "Max Uncertainty": f"Max Word NLL: {round(max_word_nll, 4)}",
            "Notes": "Re-aggregates sub-token fragments into semantic word units"
        },
        {
            "Aggregation Level": "Grapheme-normalized (Bits)",
            "Units Count": n_graphemes,
            "Mean Uncertainty (NLL)": round(bits_per_grapheme, 4),
            "Min Probability": "N/A",
            "Max Uncertainty": f"Nats/Grapheme: {round(nats_per_grapheme, 4)}",
            "Notes": "Script-invariant bits per extended grapheme cluster"
        }
    ]

    df = pd.DataFrame(summary_rows)

    print("\n" + "=" * 90)
    print(f"UNCERTAINTY AGGREGATION COMPARISON ({lang.upper()} - {model})")
    print(f"Generated Text: '{answer_text}'")
    print("=" * 90)
    print(df.to_string(index=False))
    print("=" * 90)

    # Print word-level breakdown
    print("\nWord-level Breakdown:")
    for w in words:
        sub_tokens = [t["token_str"] for t in w["tokens"]]
        print(f"  Word: '{w['word']}' | Tokens: {sub_tokens} | Word LogP: {w['word_logp']:.4f} | Prob: {math.exp(w['word_logp']):.4f}")
    print("=" * 90 + "\n")

    return df


def main():
    os.makedirs("analysis", exist_ok=True)
    all_dfs = []

    for lang_code, lang_name in [("hi", "Hindi"), ("en", "English")]:
        smoke_file = f"runs/smoke_{lang_code}.json"
        if os.path.exists(smoke_file):
            df = analyze_uncertainty(smoke_file)
            if df is not None:
                df["Language"] = lang_name
                all_dfs.append(df)

    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
        out_csv = "analysis/uncertainty_aggregations.csv"
        combined_df.to_csv(out_csv, index=False)
        print(f"[SAVED] Aggregated uncertainty comparison saved to: {out_csv}")


if __name__ == "__main__":
    main()
