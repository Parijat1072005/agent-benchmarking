# src/evaluation/llm_judge.py
"""
LLM-as-a-Judge evaluation using Groq.

For each result the judge scores three dimensions (0-3 scale):
  • Correctness   — Is the answer factually correct?
  • Completeness  — Does it cover all key information?
  • Reasoning     — Is the derivation / logic sound?

Uses llama-3.3-70b-versatile (smarter model) so judgements are reliable.
Results are cached to avoid re-judging on re-runs.
"""

import json
import logging
import time
from pathlib import Path

from groq import Groq, RateLimitError
from tenacity import (
    retry, stop_after_attempt,
    wait_exponential, retry_if_exception_type,
)
from tqdm import tqdm

import config

logger = logging.getLogger(__name__)

# ── Cache ─────────────────────────────────────────────────────────────────────

def _judge_cache_path(agent_name: str) -> Path:
    return config.EVAL_DIR / f"judge_{agent_name}.json"


def _load_judge_cache(agent_name: str) -> dict:
    p = _judge_cache_path(agent_name)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_judge_cache(agent_name: str, cache: dict) -> None:
    with open(_judge_cache_path(agent_name), "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


# ── Prompt ────────────────────────────────────────────────────────────────────

JUDGE_SYSTEM = """\
You are an expert evaluator of question-answering systems.
You will be given a question, the correct gold answer(s), and a predicted answer.
Score the predicted answer on THREE dimensions, each from 0 to 3:

  Correctness  (0=wrong, 1=partially correct, 2=mostly correct, 3=fully correct)
  Completeness (0=missing key info, 1=partial, 2=mostly complete, 3=fully complete)
  Reasoning    (0=no logic, 1=weak reasoning, 2=sound, 3=excellent reasoning)

Respond ONLY with valid JSON in this exact format (no extra text):
{
  "correctness":  <int 0-3>,
  "completeness": <int 0-3>,
  "reasoning":    <int 0-3>,
  "explanation":  "<one sentence justification>"
}
"""

JUDGE_USER = """\
Question:      {question}
Gold Answer(s): {gold}
Predicted:     {predicted}
"""


# ── Judge class ───────────────────────────────────────────────────────────────

class LLMJudge:
    """Wrapper around Groq for LLM-as-a-Judge evaluation."""

    def __init__(self):
        self.client = Groq(api_key=config.GROQ_API_KEY)
        self.model  = config.JUDGE_MODEL
        logger.info(f"LLMJudge initialised with model: {self.model}")

    @retry(
        retry=retry_if_exception_type(RateLimitError),
        wait=wait_exponential(multiplier=1, min=3, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _call(self, question: str, gold: list[str], predicted: str) -> dict:
        """Single judge call. Returns parsed score dict."""
        user_msg = JUDGE_USER.format(
            question  = question,
            gold      = " | ".join(gold),
            predicted = predicted or "(empty)",
        )
        completion = self.client.chat.completions.create(
            model       = self.model,
            messages    = [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            max_tokens  = config.JUDGE_MAX_TOKENS,
            temperature = config.JUDGE_TEMPERATURE,
        )
        raw = completion.choices[0].message.content or "{}"

        # Strip markdown fences if model adds them
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning(f"Judge returned non-JSON: {raw[:100]}")
            return {
                "correctness":  0,
                "completeness": 0,
                "reasoning":    0,
                "explanation":  "parse_error",
            }

    def judge_all(
        self,
        results: list[dict],
        agent_name: str,
        sample_size: int = 200,
        rpm_limit: int = 20,
        save_every: int = 25,
    ) -> list[dict]:
        """
        Judge a random sample of results (judging all 1000 is expensive).
        Default sample_size=200 gives statistically robust estimates.

        Returns results list with judge scores added.
        """
        import random
        random.seed(config.RANDOM_SEED)

        cache      = _load_judge_cache(agent_name)
        min_interval = 60.0 / rpm_limit

        # Filter to sample
        to_judge = [r for r in results if r.get("answer", "ERROR") != "ERROR"]
        if len(to_judge) > sample_size:
            to_judge = random.sample(to_judge, sample_size)

        logger.info(
            f"Judging {len(to_judge)} samples for {agent_name} "
            f"(cached={len(cache)})"
        )

        last_call = 0.0
        judged    = 0

        for result in tqdm(to_judge, desc=f"Judging {agent_name}"):
            qid = result["id"]
            if qid in cache:
                continue

            # Rate limiting
            elapsed = time.perf_counter() - last_call
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            last_call = time.perf_counter()

            try:
                scores = self._call(
                    question  = result["question"],
                    gold      = result["gold_answers"],
                    predicted = result.get("answer", ""),
                )
                cache[qid] = scores
            except Exception as exc:
                logger.error(f"Judge failed for {qid}: {exc}")
                cache[qid] = {
                    "correctness":  0,
                    "completeness": 0,
                    "reasoning":    0,
                    "explanation":  f"error: {exc}",
                }

            judged += 1
            if judged % save_every == 0:
                _save_judge_cache(agent_name, cache)

        _save_judge_cache(agent_name, cache)
        logger.info(f"Judge cache saved: {len(cache)} entries")

        # Merge judge scores back into results
        scored = []
        for r in results:
            qid = r["id"]
            if qid in cache:
                r = {
                    **r,
                    "judge_correctness":  cache[qid].get("correctness",  0),
                    "judge_completeness": cache[qid].get("completeness", 0),
                    "judge_reasoning":    cache[qid].get("reasoning",    0),
                    "judge_explanation":  cache[qid].get("explanation",  ""),
                    "judge_total":        (
                        cache[qid].get("correctness",  0) +
                        cache[qid].get("completeness", 0) +
                        cache[qid].get("reasoning",    0)
                    ),
                }
            scored.append(r)

        return scored


def aggregate_judge(scored_results: list[dict]) -> dict:
    """Aggregate judge scores (only over judged subset)."""
    judged = [r for r in scored_results if "judge_correctness" in r]
    n = len(judged)
    if n == 0:
        return {"judge_n": 0}

    dims = ["judge_correctness", "judge_completeness", "judge_reasoning", "judge_total"]
    summary = {"judge_n": n}
    for d in dims:
        vals = [r[d] for r in judged]
        summary[f"mean_{d}"]  = round(sum(vals) / n, 4)
        # Normalise total (max=9) to 0-1
    summary["judge_score_normalised"] = round(
        summary["mean_judge_total"] / 9.0, 4
    )
    return summary