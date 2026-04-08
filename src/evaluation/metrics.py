# src/evaluation/metrics.py
"""
Quantitative evaluation metrics.

Implements:
  - Exact Match (EM)
  - Token-level F1
  - ROUGE-L
  - Retrieval Hit Rate (did the gold context appear in retrieved docs?)
"""

import re
import string
from collections import Counter

from rouge_score import rouge_scorer

# ── Text normalisation (SQuAD-standard) ──────────────────────────────────────

def _normalise(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(text.split())
    return text


def _tokenise(text: str) -> list[str]:
    return _normalise(text).split()


# ── Core metrics ──────────────────────────────────────────────────────────────

def exact_match(prediction: str, gold_answers: list[str]) -> float:
    """
    1.0 if normalised prediction matches ANY normalised gold answer, else 0.0.
    """
    pred_norm = _normalise(prediction)
    return float(any(_normalise(g) == pred_norm for g in gold_answers))


def token_f1(prediction: str, gold_answers: list[str]) -> float:
    """
    Max token-level F1 over all gold answers.
    SQuAD-standard implementation.
    """
    pred_tokens = _tokenise(prediction)
    if not pred_tokens:
        return 0.0

    best = 0.0
    for gold in gold_answers:
        gold_tokens = _tokenise(gold)
        if not gold_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(pred_tokens)
        recall    = num_same / len(gold_tokens)
        f1        = 2 * precision * recall / (precision + recall)
        best      = max(best, f1)
    return best


_rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

def rouge_l(prediction: str, gold_answers: list[str]) -> float:
    """Max ROUGE-L F1 score over all gold answers."""
    if not prediction.strip():
        return 0.0
    best = 0.0
    for gold in gold_answers:
        score = _rouge.score(gold, prediction)["rougeL"].fmeasure
        best  = max(best, score)
    return best


def retrieval_hit(gold_context: str, retrieved_docs: list[dict]) -> float:
    """
    1.0 if the gold passage appears (substring match after normalisation)
    in any of the retrieved docs, else 0.0.
    This measures retrieval quality independent of generation.
    """
    gold_norm = _normalise(gold_context[:300])  # first 300 chars is enough
    for doc in retrieved_docs:
        if gold_norm[:100] in _normalise(doc.get("text", "")):
            return 1.0
    return 0.0


# ── Batch scorer ──────────────────────────────────────────────────────────────

def score_result(result: dict) -> dict:
    """
    Compute all quantitative metrics for a single result dict.

    Args:
        result: dict with keys: answer, gold_answers, context, retrieved_docs

    Returns:
        dict with metric keys added.
    """
    pred     = result.get("answer", "")
    golds    = result.get("gold_answers", [])
    context  = result.get("context", "")
    ret_docs = result.get("retrieved_docs", [])

    # Treat ERROR answers as empty
    if pred == "ERROR":
        pred = ""

    return {
        **result,
        "exact_match":    exact_match(pred, golds),
        "token_f1":       token_f1(pred, golds),
        "rouge_l":        rouge_l(pred, golds),
        "retrieval_hit":  retrieval_hit(context, ret_docs),
    }


def score_all(results: list[dict]) -> list[dict]:
    """Score a full list of results. Returns list with metrics added."""
    return [score_result(r) for r in results]


def aggregate(scored_results: list[dict]) -> dict:
    """
    Compute mean of each metric across all results.
    Returns a summary dict.
    """
    metrics = ["exact_match", "token_f1", "rouge_l", "retrieval_hit"]
    n = len(scored_results)
    if n == 0:
        return {}

    summary = {"n": n}
    for m in metrics:
        vals = [r.get(m, 0.0) for r in scored_results]
        summary[f"mean_{m}"]   = round(sum(vals) / n, 4)
        summary[f"median_{m}"] = round(sorted(vals)[n // 2], 4)

    # Token usage & latency
    summary["mean_latency_ms"]    = round(
        sum(r.get("latency_ms", 0)    for r in scored_results) / n, 2)
    summary["mean_input_tokens"]  = round(
        sum(r.get("input_tokens", 0)  for r in scored_results) / n, 2)
    summary["mean_output_tokens"] = round(
        sum(r.get("output_tokens", 0) for r in scored_results) / n, 2)
    summary["mean_iterations"]    = round(
        sum(r.get("iterations", 1)    for r in scored_results) / n, 2)

    return summary