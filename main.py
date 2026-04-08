# main.py
"""
Agent Benchmarking — Main Entry Point
======================================
Runs the full pipeline:
  1. Load SQuAD dataset + build FAISS index
  2. Run SimpleRAG  over all queries
  3. Run AgenticRAG over all queries
  4. Score with quantitative metrics
  5. Score with LLM-as-a-Judge
  6. Generate visualisation charts
  7. Write Markdown report

Usage:
    python main.py                    # full run (1000 queries)
    python main.py --queries 50       # quick smoke test
    python main.py --skip-judge       # skip LLM judge (faster)
    python main.py --agent simple     # run only SimpleRAG
    python main.py --agent agentic    # run only AgenticRAG
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import config
from src.data.loader import load_squad
from src.data.preprocessor import build_index
from src.agents.simple_rag import SimpleRAGAgent
from src.agents.agentic_rag import AgenticRAGAgent
from src.benchmark.runner import run_benchmark
from src.evaluation.metrics import score_all, aggregate
from src.evaluation.llm_judge import LLMJudge, aggregate_judge
from src.evaluation.report import write_report
from src.visualization.charts import generate_all_charts

# ── Logging setup ─────────────────────────────────────────────────────────────

logging.basicConfig(
    level   = getattr(logging, config.LOG_LEVEL),
    format  = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(config.EVAL_DIR / "run.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger  = logging.getLogger(__name__)
console = Console()


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Agent Benchmarking Pipeline")
    p.add_argument("--queries",     type=int, default=config.NUM_QUERIES,
                   help="Number of SQuAD queries to benchmark on")
    p.add_argument("--agent",       choices=["simple", "agentic", "both"],
                   default="both",  help="Which agent(s) to run")
    p.add_argument("--skip-judge",  action="store_true",
                   help="Skip the LLM-as-a-Judge evaluation step")
    p.add_argument("--skip-charts", action="store_true",
                   help="Skip chart generation")
    p.add_argument("--force-reload",action="store_true",
                   help="Re-download dataset and rebuild FAISS index")
    return p.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _print_summary_table(summaries: dict, judge_summaries: dict) -> None:
    table = Table(title="Benchmark Results Summary", show_header=True)
    table.add_column("Metric",    style="bold cyan", width=28)
    for agent in summaries:
        table.add_column(agent, justify="right", width=14)

    rows = [
        ("Exact Match",         "mean_exact_match"),
        ("Token F1",            "mean_token_f1"),
        ("ROUGE-L",             "mean_rouge_l"),
        ("Retrieval Hit Rate",  "mean_retrieval_hit"),
        ("Mean Latency (ms)",   "mean_latency_ms"),
        ("Mean Input Tokens",   "mean_input_tokens"),
        ("Mean Iterations",     "mean_iterations"),
    ]

    for label, key in rows:
        vals = [str(summaries[a].get(key, "—")) for a in summaries]
        table.add_row(label, *vals)

    if judge_summaries and any(judge_summaries.values()):
        table.add_section()
        j_rows = [
            ("Judge Correctness",  "mean_judge_correctness"),
            ("Judge Completeness", "mean_judge_completeness"),
            ("Judge Reasoning",    "mean_judge_reasoning"),
            ("Judge Score (0-1)",  "judge_score_normalised"),
        ]
        for label, key in j_rows:
            vals = [str(judge_summaries.get(a, {}).get(key, "—"))
                    for a in summaries]
            table.add_row(label, *vals)

    console.print(table)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    console.print(Panel.fit(
        "[bold cyan]Agent Benchmarking Pipeline[/bold cyan]\n"
        f"Queries: {args.queries}  |  Agent: {args.agent}  |  "
        f"Model: {config.GENERATION_MODEL}",
        border_style="cyan",
    ))

    # ── Step 1: Data ──────────────────────────────────────────────────────────
    console.print("\n[bold]Step 1/6 — Loading dataset …[/bold]")
    queries, corpus = load_squad(
        num_queries  = args.queries,
        force_reload = args.force_reload,
    )
    console.print(
        f"  ✓ {len(queries)} queries loaded  |  "
        f"corpus size: {len(corpus)} passages"
    )

    # ── Step 2: Index ─────────────────────────────────────────────────────────
    console.print("\n[bold]Step 2/6 — Building FAISS index …[/bold]")
    index, corp = build_index(corpus, force_rebuild=args.force_reload)
    console.print(f"  ✓ Index ready: {index.ntotal} vectors")

    # ── Step 3: Run agents ────────────────────────────────────────────────────
    console.print("\n[bold]Step 3/6 — Running agents …[/bold]")
    results_by_agent: dict[str, list[dict]] = {}

    if args.agent in ("simple", "both"):
        simple_agent = SimpleRAGAgent(index=index, corpus=corp)
        results_by_agent["SimpleRAG"] = run_benchmark(
            agent   = simple_agent,
            queries = queries,
        )

    if args.agent in ("agentic", "both"):
        agentic_agent = AgenticRAGAgent(index=index, corpus=corp)
        results_by_agent["AgenticRAG"] = run_benchmark(
            agent   = agentic_agent,
            queries = queries,
        )

    # ── Step 4: Quantitative metrics ──────────────────────────────────────────
    console.print("\n[bold]Step 4/6 — Computing quantitative metrics …[/bold]")
    summaries: dict[str, dict] = {}

    for agent_name, results in results_by_agent.items():
        scored    = score_all(results)
        summaries[agent_name] = aggregate(scored)

        # Save scored results
        out = config.EVAL_DIR / f"scored_{agent_name}.json"
        out.write_text(
            json.dumps(scored, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        results_by_agent[agent_name] = scored
        console.print(
            f"  ✓ {agent_name}: "
            f"F1={summaries[agent_name]['mean_token_f1']:.4f}  "
            f"EM={summaries[agent_name]['mean_exact_match']:.4f}"
        )

    # ── Step 5: LLM-as-a-Judge ────────────────────────────────────────────────
    judge_summaries: dict[str, dict] = {a: {} for a in results_by_agent}

    if not args.skip_judge:
        console.print("\n[bold]Step 5/6 — LLM-as-a-Judge evaluation …[/bold]")
        judge = LLMJudge()

        for agent_name, scored in results_by_agent.items():
            judged = judge.judge_all(scored, agent_name=agent_name)
            results_by_agent[agent_name] = judged
            judge_summaries[agent_name]  = aggregate_judge(judged)
            console.print(
                f"  ✓ {agent_name}: "
                f"judge_score={judge_summaries[agent_name].get('judge_score_normalised', '—')}"
            )
    else:
        console.print("\n[dim]Step 5/6 — LLM Judge skipped.[/dim]")

    # ── Step 6: Charts + Report ───────────────────────────────────────────────
    chart_paths: list[Path] = []

    if not args.skip_charts:
        console.print("\n[bold]Step 6/6 — Generating charts …[/bold]")
        chart_paths = generate_all_charts(
            results_by_agent = results_by_agent,
            summaries        = summaries,
            judge_summaries  = judge_summaries,
        )
        console.print(f"  ✓ {len(chart_paths)} charts saved → evaluation/charts/")

    report_path = write_report(
        summaries        = summaries,
        judge_summaries  = judge_summaries,
        chart_paths      = chart_paths,
        generation_model = config.GENERATION_MODEL,
        judge_model      = config.JUDGE_MODEL,
        num_queries      = args.queries,
    )
    console.print(f"\n  ✓ Report → {report_path}")

    # ── Summary table ─────────────────────────────────────────────────────────
    console.print()
    _print_summary_table(summaries, judge_summaries)

    console.print(Panel.fit(
        "[bold green]✓ Benchmark complete![/bold green]\n"
        f"Results in: [cyan]{config.EVAL_DIR}[/cyan]",
        border_style="green",
    ))


if __name__ == "__main__":
    main()