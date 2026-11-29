"""
Appendix B Implementation: Multilingual Smoke Test.
Generates an answer to one Hindi and one English question using a small model,
extracts per-token log probabilities and entropy, and saves outputs to JSON.
Satisfies Deliverable 2 of the 13-page execution plan.
"""

import json
import os
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def run_smoke_test(
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    output_dir: str = "runs",
    max_new_tokens: int = 24,
):
    os.makedirs(output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model '{model_name}' on {device.upper()}...")

    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        local_files_only=True,
        torch_dtype=torch.float32,
    ).to(device)
    model.eval()

    questions = [
        {"language": "Hindi", "id": "hi", "question": "भारत की राजधानी क्या है?"},
        {"language": "English", "id": "en", "question": "What is the capital of India?"},
    ]

    all_results = {}

    for q_item in questions:
        lang = q_item["language"]
        q_id = q_item["id"]
        q_text = q_item["question"]

        # Format prompt using chat template if available, else standard instruction
        try:
            messages = [{"role": "user", "content": q_text}]
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            prompt = f"<|user|>\n{q_text}</s>\n<|assistant|>\n"

        inputs = tok(prompt, return_tensors="pt").to(device)
        input_len = inputs.input_ids.shape[1]

        # Generate tokens step by step to collect logits and probabilities
        curr_input_ids = inputs.input_ids.clone()
        generated_token_ids = []
        token_records = []

        with torch.no_grad():
            for _ in range(max_new_tokens):
                outputs = model(input_ids=curr_input_ids)
                next_token_logits = outputs.logits[0, -1, :]

                # Softmax and entropy
                probs = F.softmax(next_token_logits, dim=-1)
                log_probs = F.log_softmax(next_token_logits, dim=-1)
                entropy = -(probs * log_probs).nan_to_num(0.0).sum().item()

                # Greedy selection
                next_token = torch.argmax(next_token_logits).item()
                next_logp = log_probs[next_token].item()
                next_prob = probs[next_token].item()
                token_str = tok.decode([next_token])

                generated_token_ids.append(next_token)
                token_records.append({
                    "step": len(generated_token_ids),
                    "token_id": next_token,
                    "token_str": token_str,
                    "token_logp": round(next_logp, 4),
                    "token_prob": round(next_prob, 4),
                    "token_entropy": round(entropy, 4),
                })

                if next_token == tok.eos_token_id:
                    break

                curr_input_ids = torch.cat(
                    [curr_input_ids, torch.tensor([[next_token]], device=device)], dim=1
                )

        full_answer = tok.decode(generated_token_ids, skip_special_tokens=True).strip()
        mean_nll = -sum(r["token_logp"] for r in token_records) / len(token_records) if token_records else 0.0
        mean_entropy = sum(r["token_entropy"] for r in token_records) / len(token_records) if token_records else 0.0
        max_entropy = max(r["token_entropy"] for r in token_records) if token_records else 0.0
        min_prob = min(r["token_prob"] for r in token_records) if token_records else 0.0

        result_payload = {
            "model": model_name,
            "language": lang,
            "question": q_text,
            "prompt": prompt,
            "answer": full_answer,
            "n_tokens": len(token_records),
            "summary_metrics": {
                "mean_nll": round(mean_nll, 4),
                "mean_entropy": round(mean_entropy, 4),
                "max_entropy": round(max_entropy, 4),
                "min_prob": round(min_prob, 4),
            },
            "tokens": token_records,
        }

        # Save language specific JSON
        lang_json_path = os.path.join(output_dir, f"smoke_{q_id}.json")
        with open(lang_json_path, "w", encoding="utf-8") as f:
            json.dump(result_payload, f, ensure_ascii=False, indent=2)
        print(f"[{lang}] Saved to {lang_json_path}")
        print(f"  Question: {q_text}")
        print(f"  Answer:   {full_answer}")
        print(f"  Metrics:  Mean NLL: {mean_nll:.4f} | Max Entropy: {max_entropy:.4f} | Min Prob: {min_prob:.4f}\n")

        all_results[lang] = result_payload

    # Save combined smoke_test.json as requested in Deliverable 2
    combined_path = os.path.join(output_dir, "smoke_test.json")
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"[COMPLETE] Combined smoke test saved to: {combined_path}")


if __name__ == "__main__":
    run_smoke_test()
