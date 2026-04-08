# src/visualization/charts.py
"""
Generates all benchmark visualisation charts.
Saves PNGs to evaluation/charts/.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config

logger  = logging.getLogger(__name__)
OUT_DIR = config.EVAL_DIR / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "SimpleRAG":  "#4C9BE8",
    "AgenticRAG": "#E8844C",
}


def _save(fig: plt.Figure, name: str) -> Path:
    path = OUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Chart saved → {path}")
    return path


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor":   "white",
        "font.family":      "DejaVu Sans",
    })


# ── 1. Bar chart: metric comparison ──────────────────────────────────────────

def plot_metric_comparison(summaries: dict[str, dict]) -> Path:
    _apply_style()
    metrics       = ["mean_exact_match", "mean_token_f1",
                     "mean_rouge_l",     "mean_retrieval_hit"]
    metric_labels = ["Exact Match", "Token F1", "ROUGE-L", "Retrieval Hit"]
    agents = list(summaries.keys())
    x      = np.arange(len(metrics))
    width  = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, agent in enumerate(agents):
        vals   = [summaries[agent].get(m, 0) for m in metrics]
        offset = (i - 0.5) * width
        bars   = ax.bar(x + offset, vals, width,
                        label=agent, color=PALETTE.get(agent, "#888"),
                        edgecolor="white", linewidth=0.8)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.set_title("Agent Comparison — Quantitative Metrics",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.4)
    return _save(fig, "metric_comparison")


# ── 2. Score distribution (box + strip) ──────────────────────────────────────

def plot_score_distributions(
    results_by_agent: dict[str, list[dict]],
    metric: str = "token_f1",
) -> Path:
    _apply_style()
    rows = []
    for agent, results in results_by_agent.items():
        for r in results:
            if metric in r:
                rows.append({"Agent": agent, metric: r[metric]})

    df  = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 6))

    # ── FIX: pass hue= to suppress FutureWarning ─────────────────────────
    sns.boxplot(
        data=df, x="Agent", y=metric, hue="Agent",
        palette=PALETTE, width=0.45, linewidth=1.2,
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.3},
        legend=False, ax=ax,
    )
    sns.stripplot(
        data=df, x="Agent", y=metric, hue="Agent",
        palette=PALETTE, size=2.5, alpha=0.25, jitter=True,
        legend=False, ax=ax,
    )

    label = metric.replace("_", " ").title()
    ax.set_title(f"Score Distribution — {label}",
                 fontsize=14, fontweight="bold")
    ax.set_ylabel(label, fontsize=12)
    ax.set_xlabel("")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(axis="y", alpha=0.4)
    return _save(fig, f"distribution_{metric}")


# ── 3. Latency distribution ───────────────────────────────────────────────────

def plot_latency(results_by_agent: dict[str, list[dict]]) -> Path:
    _apply_style()
    fig, ax = plt.subplots(figsize=(9, 5))
    for agent, results in results_by_agent.items():
        lats = [r["latency_ms"] for r in results if r.get("latency_ms", 0) > 0]
        sns.kdeplot(lats, ax=ax, label=agent,
                    color=PALETTE.get(agent, "#888"),
                    fill=True, alpha=0.25, linewidth=2)
    ax.set_xlabel("Latency (ms)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Response Latency Distribution",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.4)
    return _save(fig, "latency_distribution")


# ── 4. LLM Judge radar chart ──────────────────────────────────────────────────

def plot_judge_radar(judge_summaries: dict[str, dict]) -> Path:
    _apply_style()
    dims   = ["Correctness", "Completeness", "Reasoning"]
    keys   = ["mean_judge_correctness",
              "mean_judge_completeness",
              "mean_judge_reasoning"]
    n_dims = len(dims)
    angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    for agent, summary in judge_summaries.items():
        vals  = [summary.get(k, 0) / 3.0 for k in keys]
        vals += vals[:1]
        ax.plot(angles, vals, "o-", linewidth=2,
                label=agent, color=PALETTE.get(agent, "#888"))
        ax.fill(angles, vals, alpha=0.15, color=PALETTE.get(agent, "#888"))

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dims, fontsize=13)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.75", "1.5", "2.25", "3.0"], fontsize=8)
    ax.set_title("LLM Judge Scores (Radar)", fontsize=14,
                 fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=11)
    ax.grid(alpha=0.4)
    return _save(fig, "judge_radar")


# ── 5. Iterations histogram ───────────────────────────────────────────────────

def plot_iterations(results_by_agent: dict[str, list[dict]]) -> Path:
    _apply_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    agent_list = list(results_by_agent.keys())

    for idx, agent in enumerate(agent_list):
        results      = results_by_agent[agent]
        iters        = [r.get("iterations", 1) for r in results]
        unique_iters = sorted(set(iters))
        counts       = [iters.count(i) for i in unique_iters]
        x_pos        = [x + idx * 0.35 for x in unique_iters]
        ax.bar(x_pos, counts, width=0.33,
               label=agent, color=PALETTE.get(agent, "#888"),
               edgecolor="white")

    ax.set_xlabel("Number of Iterations / LLM Calls", fontsize=12)
    ax.set_ylabel("Query Count", fontsize=12)
    ax.set_title("Agentic Loop Iterations per Query",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.4)
    return _save(fig, "iterations_histogram")


# ── 6. Token usage comparison ─────────────────────────────────────────────────

def plot_token_usage(summaries: dict[str, dict]) -> Path:
    _apply_style()
    agents     = list(summaries.keys())
    in_tokens  = [summaries[a].get("mean_input_tokens",  0) for a in agents]
    out_tokens = [summaries[a].get("mean_output_tokens", 0) for a in agents]
    x          = np.arange(len(agents))

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - 0.2, in_tokens,  0.38, label="Input tokens",
                   color="#5B9BD5", edgecolor="white")
    bars2 = ax.bar(x + 0.2, out_tokens, 0.38, label="Output tokens",
                   color="#ED7D31", edgecolor="white")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1,
                    f"{h:.0f}", ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(agents, fontsize=12)
    ax.set_ylabel("Mean Tokens per Query", fontsize=12)
    ax.set_title("Token Usage Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.4)
    return _save(fig, "token_usage")


# ── Master function ───────────────────────────────────────────────────────────

def generate_all_charts(
    results_by_agent: dict[str, list[dict]],
    summaries:        dict[str, dict],
    judge_summaries:  dict[str, dict],
) -> list[Path]:
    paths = []
    paths.append(plot_metric_comparison(summaries))
    for metric in ["token_f1", "exact_match", "rouge_l"]:
        paths.append(plot_score_distributions(results_by_agent, metric))
    paths.append(plot_latency(results_by_agent))
    if any(judge_summaries.values()):
        paths.append(plot_judge_radar(judge_summaries))
    paths.append(plot_iterations(results_by_agent))
    paths.append(plot_token_usage(summaries))
    return paths