# src/benchmark/runner.py
"""
Benchmark Runner
────────────────
Iterates over all queries, runs each agent, collects results,
and writes raw output to evaluation/results_{agent_name}.json.

Features:
- Resume support (skips already-completed queries)
- Per-request rate-limit sleep to respect Groq free-tier limits
- Rich progress bar with live stats
- Catches per-query errors without crashing the full run
"""

import json
import logging
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import (
    Progress, SpinnerColumn, BarColumn,
    TextColumn, TimeElapsedColumn, TimeRemainingColumn,
    MofNCompleteColumn,
)

import config
from src.agents.base import BaseAgent, AgentResult
from src.data.loader import QueryItem

logger  = logging.getLogger(__name__)
console = Console()


# ── Result file helpers ───────────────────────────────────────────────────────

def _results_path(agent_name: str) -> Path:
    return config.EVAL_DIR / f"results_{agent_name}.json"


def _load_existing(agent_name: str) -> dict[str, Any]:
    """Load already-completed results keyed by query id."""
    p = _results_path(agent_name)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        # data is a list of result dicts
        return {r["id"]: r for r in data}
    return {}


def _save_results(agent_name: str, results: list[dict]) -> None:
    p = _results_path(agent_name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved {len(results)} results → {p}")


# ── Core runner ───────────────────────────────────────────────────────────────

def run_benchmark(
    agent: BaseAgent,
    queries: list[QueryItem],
    rpm_limit: int = config.GROQ_RPM_LIMIT,
    save_every: int = 50,
) -> list[dict[str, Any]]:
    """
    Run `agent` over all `queries`.

    Args:
        agent:      Any agent inheriting BaseAgent.
        queries:    List of QueryItem dicts from the loader.
        rpm_limit:  Max requests per minute (Groq free tier ≈ 25-30).
        save_every: Checkpoint to disk every N queries.

    Returns:
        List of result dicts (one per query).
    """
    agent_name   = agent.name
    existing     = _load_existing(agent_name)
    results_dict = dict(existing)  # id → result

    # Figure out which queries still need to run
    pending = [q for q in queries if q["id"] not in results_dict]
    console.print(
        f"\n[bold cyan]{agent_name}[/bold cyan]  "
        f"total={len(queries)}  "
        f"already_done={len(existing)}  "
        f"pending=[bold]{len(pending)}[/bold]"
    )

    if not pending:
        console.print("[green]All queries already completed. Skipping.[/green]")
        return list(results_dict.values())

    # Rate-limit: min seconds between requests
    min_interval = 60.0 / rpm_limit  # e.g. 60/25 = 2.4s

    errors       = 0
    last_call_ts = 0.0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(
            f"[cyan]{agent_name}[/cyan]",
            total=len(pending),
        )

        for query in pending:
            # ── Rate limiting ──────────────────────────────────────────────
            elapsed = time.perf_counter() - last_call_ts
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            last_call_ts = time.perf_counter()

            # ── Run agent ──────────────────────────────────────────────────
            try:
                result: AgentResult = agent.run(query["question"])

                row: dict[str, Any] = {
                    "id":           query["id"],
                    "question":     query["question"],
                    "gold_answers": query["answers"],
                    "context":      query["context"],
                    "title":        query["title"],
                    **result.to_dict(),
                }
                results_dict[query["id"]] = row

            except Exception as exc:
                errors += 1
                logger.error(
                    f"Error on query {query['id']!r}: {exc}",
                    exc_info=True,
                )
                results_dict[query["id"]] = {
                    "id":           query["id"],
                    "question":     query["question"],
                    "gold_answers": query["answers"],
                    "context":      query["context"],
                    "title":        query["title"],
                    "answer":       "ERROR",
                    "retrieved_docs": [],
                    "latency_ms":   0.0,
                    "input_tokens": 0,
                    "output_tokens":0,
                    "iterations":   0,
                    "error":        str(exc),
                }

            progress.advance(task)

            # ── Periodic checkpoint ────────────────────────────────────────
            completed = sum(
                1 for r in results_dict.values() if "answer" in r
            )
            if completed % save_every == 0:
                _save_results(agent_name, list(results_dict.values()))

    # Final save
    final_results = list(results_dict.values())
    _save_results(agent_name, final_results)

    console.print(
        f"\n[bold green]✓ {agent_name} done.[/bold green]  "
        f"completed={len(final_results)}  errors={errors}"
    )
    return final_results