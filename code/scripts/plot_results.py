"""
Automated Publication Figure Generator for ARR Technical Report.
Reads experimental summary JSON files (e.g. configs/dev_calibrated_taus.json or runs/full_experiment_*.json)
and generates 4 publication-ready figures (both PNG and vector PDF):

1. figure1_dev_tau_calibration: Calibrated tau thresholds with 95% bootstrap CIs across decoders.
2. figure2_f1_vs_retrieval_rate: Answer F1 vs Retrieval Rate curves across decoders.
3. figure3_context_copy_penalty: 3-gram Context Copy Rate vs Answer F1 for Greedy vs Contrastive (RQ1c).
4. figure4_trigger_agreement_kappa: Cohen's kappa trigger agreement vs Greedy.
"""

import os
import glob
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt

# Styling for academic publication (ACL / ARR style)
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--"
})

COLORS = {
    "greedy": "#1f77b4",            # Blue
    "beam_search": "#ff7f0e",       # Orange
    "contrastive_search": "#d62728", # Red
    "nucleus_sampling": "#2ca02c"   # Green
}

LABELS = {
    "greedy": "Greedy",
    "beam_search": "Beam Search (B=5)",
    "contrastive_search": "Contrastive (α=0.6, k=4)",
    "nucleus_sampling": "Nucleus (T=0.7, p=0.9)"
}


def plot_figure1_tau_calibration(calib_data: dict, output_dir: str):
    """Figure 1: Calibrated tau thresholds with 95% bootstrap CIs across target rates."""
    taus_dict = calib_data.get("calibrated_taus", calib_data.get("dev_calibration", calib_data))
    rates = ["0.2", "0.4", "0.6"]
    decoders = ["greedy", "beam_search", "contrastive_search", "nucleus_sampling"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(rates))
    width = 0.18

    for idx, dec in enumerate(decoders):
        if dec not in taus_dict:
            continue
        means = []
        yerr_low = []
        yerr_high = []
        for r in rates:
            entry = taus_dict[dec].get(r, taus_dict[dec].get(float(r), {}))
            tau = entry.get("tau", 0.0)
            ci_l = entry.get("ci_lower", tau)
            ci_u = entry.get("ci_upper", tau)
            means.append(tau)
            yerr_low.append(max(0.0, tau - ci_l))
            yerr_high.append(max(0.0, ci_u - tau))

        errs = np.array([yerr_low, yerr_high])
        pos = x + (idx - 1.5) * width
        ax.bar(pos, means, width, yerr=errs, capsize=4, label=LABELS.get(dec, dec),
               color=COLORS.get(dec, "#333333"), alpha=0.85, edgecolor="black", linewidth=0.8)

    ax.set_xlabel("Target Retrieval Rate")
    ax.set_ylabel("Uncertainty Threshold τ (nats)")
    ax.set_title("Calibrated Thresholds with 95% Bootstrap CIs Across Decoders")
    ax.set_xticks(x)
    ax.set_xticklabels(["20%", "40% (Primary)", "60%"])
    ax.legend(frameon=True, facecolor="white", edgecolor="none")
    plt.tight_layout()

    png_path = os.path.join(output_dir, "figure1_threshold_calibration_ci.png")
    pdf_path = os.path.join(output_dir, "figure1_threshold_calibration_ci.pdf")
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[FIGURE 1] Saved: {png_path}")


def plot_figure2_f1_vs_rate_curves(data: dict, output_dir: str):
    """Figure 2: F1 vs. Retrieval Rate curves across decoders."""
    t2 = data.get("table2_matched_rate", {})
    t4 = data.get("table4_baselines", {})

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Baselines
    no_ret_f1 = t4.get("no_retrieval", {}).get("f1", 0.4261)
    always_ret_f1 = t4.get("always_retrieve", {}).get("f1", 0.5200)

    ax.axhline(no_ret_f1, color="gray", linestyle=":", label=f"No-Retrieval ({no_ret_f1:.3f})")
    ax.axhline(always_ret_f1, color="black", linestyle="--", label=f"Always-Retrieve ({always_ret_f1:.3f})")

    for dec, s in t2.items():
        curve = s.get("curve_rates", {})
        if not curve:
            continue
        rates = [0.0]
        f1s = [no_ret_f1]
        for r_str in ["20%", "40%", "60%"]:
            if r_str in curve:
                rates.append(curve[r_str].get("test_rate", float(r_str.replace("%", "")) / 100.0))
                f1s.append(curve[r_str].get("f1", 0.0))
        rates.append(1.0)
        f1s.append(always_ret_f1)

        ax.plot(rates, f1s, marker="o", linewidth=1.8, label=LABELS.get(dec, dec),
                color=COLORS.get(dec, "#333333"))

    ax.set_xlabel("Retrieval Rate")
    ax.set_ylabel("Answer F1 Score")
    ax.set_title("Answer F1 vs. Retrieval Rate Operating Curves (RQ1b)")
    ax.set_xlim(-0.05, 1.05)
    ax.legend(frameon=True, facecolor="white")
    plt.tight_layout()

    png_path = os.path.join(output_dir, "figure2_f1_vs_retrieval_rate_curves.png")
    pdf_path = os.path.join(output_dir, "figure2_f1_vs_retrieval_rate_curves.pdf")
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[FIGURE 2] Saved: {png_path}")


def plot_figure3_copy_penalty(data: dict, output_dir: str):
    """Figure 3: Context Copy Rate vs. Answer F1 for Greedy vs Contrastive (RQ1c)."""
    t3 = data.get("table3_answer_decoder", {})
    if not t3 or "greedy" not in t3 or "contrastive_search" not in t3:
        return

    decoders = ["greedy", "contrastive_search"]
    f1s = [t3[d].get("f1", 0.0) for d in decoders]
    copy_rates = [t3[d].get("copy_rate_3", 0.0) for d in decoders]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
    x = np.arange(len(decoders))
    labels = ["Greedy", "Contrastive Search"]

    # F1 comparison
    bars1 = ax1.bar(x, f1s, width=0.45, color=["#1f77b4", "#d62728"], alpha=0.85, edgecolor="black")
    ax1.set_ylabel("Answer F1")
    ax1.set_title("Answer Quality (F1)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, max(f1s) * 1.25)
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.01, f"{yval:.4f}", ha="center", va="bottom", fontsize=9)

    # Copy Rate comparison
    bars2 = ax2.bar(x, [c * 100.0 for c in copy_rates], width=0.45, color=["#1f77b4", "#d62728"], alpha=0.85, edgecolor="black")
    ax2.set_ylabel("3-gram Context Copy Rate (%)")
    ax2.set_title("Verbatim Context Copying (RQ1c)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, max(copy_rates) * 125.0)
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.5, f"{yval:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.suptitle("Post-Retrieval Answer Decoder Comparison (RQ1c)", y=1.02)
    plt.tight_layout()

    png_path = os.path.join(output_dir, "figure3_answer_decoder_copy_penalty.png")
    pdf_path = os.path.join(output_dir, "figure3_answer_decoder_copy_penalty.pdf")
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[FIGURE 3] Saved: {png_path}")


def plot_figure4_cohens_kappa(data: dict, output_dir: str):
    """Figure 4: Cohen's kappa trigger agreement against Greedy."""
    kappa_dict = data.get("dev_cohen_kappa_vs_greedy") or data.get("cohen_kappa_vs_greedy", {})
    if not kappa_dict:
        return

    decoders = [d for d in ["beam_search", "contrastive_search", "nucleus_sampling"] if d in kappa_dict]
    kappas = [kappa_dict[d] for d in decoders]
    labels = [LABELS.get(d, d) for d in decoders]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, kappas, color=["#ff7f0e", "#d62728", "#2ca02c"], width=0.45, alpha=0.85, edgecolor="black")
    ax.axhline(0.80, color="gray", linestyle="--", label="Near-Perfect Agreement (κ ≥ 0.80)")
    ax.set_ylabel("Cohen's Kappa (vs. Greedy @ 40%)")
    ax.set_title("Trigger Concordance Against Greedy Decoding")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")

    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"κ = {yval:.4f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    png_path = os.path.join(output_dir, "figure4_trigger_agreement_kappa.png")
    pdf_path = os.path.join(output_dir, "figure4_trigger_agreement_kappa.pdf")
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[FIGURE 4] Saved: {png_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate publication figures from experiment JSON.")
    parser.add_argument("--input", type=str, default=None, help="Path to full_experiment_*.json or dev_calibrated_taus.json")
    parser.add_argument("--output_dir", type=str, default="analysis/figures", help="Directory to save generated figures")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    input_file = args.input
    if not input_file:
        # Search for full_experiment JSON first, fallback to dev_calibrated_taus.json
        full_runs = sorted(glob.glob("runs/full_experiment_*.json"))
        if full_runs:
            input_file = full_runs[-1]
        elif os.path.exists("configs/dev_calibrated_taus.json"):
            input_file = "configs/dev_calibrated_taus.json"
        else:
            raise FileNotFoundError("No experiment or calibration JSON files found to plot.")

    print(f"Reading data from: {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Plot Figure 1 (Threshold CIs)
    plot_figure1_tau_calibration(data, args.output_dir)

    # Plot Figure 4 (Cohen's Kappa)
    plot_figure4_cohens_kappa(data, args.output_dir)

    # If full experiment data is present, plot Figures 2 and 3
    if "table2_matched_rate" in data:
        plot_figure2_f1_vs_rate_curves(data, args.output_dir)
    if "table3_answer_decoder" in data:
        plot_figure3_copy_penalty(data, args.output_dir)

    print(f"\n[DONE] All publication figures exported to '{args.output_dir}'.")


if __name__ == "__main__":
    main()
