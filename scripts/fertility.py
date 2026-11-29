"""
Appendix A Implementation: Tokenizer Fertility & Fragmentation Measurement.
Computes tokens per word, tokens per grapheme cluster, and Single-Token
Representation Ratio (STRR) across tokenizers for Hindi and English.
Saves results to analysis/fertility_table.csv.
"""

import os
import regex
import pandas as pd
from transformers import AutoTokenizer

MODELS = {
    "qwen2.5": "Qwen/Qwen2.5-7B-Instruct",
    "llama3.1": "NousResearch/Meta-Llama-3.1-8B-Instruct",
    "gemma2": "unsloth/gemma-2-2b-it",
    "olmo2": "allenai/OLMo-2-1124-7B-Instruct",
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
}

# Standard sample sentences representing typical general text in Hindi (Devanagari) and English (Latin)
SAMPLE_TEXTS = {
    "Hindi": [
        "भारत की राजधानी नई दिल्ली है। यह एक ऐतिहासिक और सांस्कृतिक शहर है।",
        "हिमालय पर्वतमाला विश्व की सबसे ऊँची पर्वत श्रृंखला है।",
        "शिक्षा और ज्ञान मानव जीवन के सबसे महत्वपूर्ण अंग हैं।",
        "विज्ञान और प्रौद्योगिकी के क्षेत्र में भारत ने उल्लेखनीय प्रगति की है।"
    ],
    "English": [
        "New Delhi is the capital of India. It is a historic and cultural city.",
        "The Himalayan mountain range is the highest mountain chain in the world.",
        "Education and knowledge are among the most essential parts of human life.",
        "India has made remarkable progress in the fields of science and technology."
    ]
}


def graphemes(s: str) -> int:
    """Computes number of extended grapheme clusters in a string."""
    return len(regex.findall(r"\X", s))


def measure_fertility(output_csv: str = "analysis/fertility_table.csv"):
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    rows = []

    print("Measuring Tokenizer Fertility across Hindi and English...")

    for lang_name, sents in SAMPLE_TEXTS.items():
        n_words = sum(len(s.split()) for s in sents)
        n_graph = sum(graphemes(s) for s in sents)
        words = [w for s in sents for w in s.split()]

        for m_name, m_id in MODELS.items():
            try:
                # Load tokenizer offline from cached files
                tok = AutoTokenizer.from_pretrained(m_id, local_files_only=True)
            except Exception as e:
                try:
                    tok = AutoTokenizer.from_pretrained(m_id)
                except Exception as e2:
                    print(f"  [Skip] Could not load tokenizer for {m_name} ({m_id}): {e2}")
                    continue

            n_tok = sum(len(tok(s, add_special_tokens=False).input_ids) for s in sents)
            one = sum(len(tok(" " + w, add_special_tokens=False).input_ids) == 1 for w in words)

            fertility = n_tok / n_words if n_words > 0 else 0.0
            tok_per_graph = n_tok / n_graph if n_graph > 0 else 0.0
            strr = one / len(words) if words else 0.0

            rows.append({
                "language": lang_name,
                "model": m_name,
                "tokens": n_tok,
                "words": n_words,
                "graphemes": n_graph,
                "fertility": round(fertility, 3),
                "tok_per_grapheme": round(tok_per_graph, 3),
                "STRR": round(strr, 3)
            })

    df = pd.DataFrame(rows)
    print("\n" + "=" * 80)
    print("TOKENIZER FERTILITY & FRAGMENTATION TABLE")
    print("=" * 80)
    print(df.to_string(index=False))
    print("=" * 80)

    df.to_csv(output_csv, index=False)
    print(f"\n[SAVED] Fertility table written to: {output_csv}")
    return df


if __name__ == "__main__":
    measure_fertility()
