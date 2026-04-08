# src/data/loader.py
"""
Loads and caches the SQuAD v1.1 validation dataset from HuggingFace.
Returns a list of standardized query dicts and a deduplicated context corpus.
"""

import json
import logging
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset
from tqdm import tqdm

import config

logger = logging.getLogger(__name__)


# ── Types ─────────────────────────────────────────────────────────────────────

QueryItem = dict[str, Any]
"""
{
    "id":           str,        # unique question id
    "question":     str,        # the question text
    "context":      str,        # the gold passage
    "answers":      list[str],  # list of acceptable answer strings
    "title":        str,        # article title
}
"""

CorpusItem = dict[str, Any]
"""
{
    "doc_id":   str,
    "text":     str,
    "title":    str,
}
"""


# ── Cache helpers ─────────────────────────────────────────────────────────────

def _cache_path(name: str) -> Path:
    return config.CACHE_DIR / f"{name}.json"


def _save_cache(data: Any, name: str) -> None:
    with open(_cache_path(name), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info(f"Cached {name} → {_cache_path(name)}")


def _load_cache(name: str) -> Any | None:
    p = _cache_path(name)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


# ── Main loader ───────────────────────────────────────────────────────────────

def load_squad(
    num_queries: int = config.NUM_QUERIES,
    seed: int = config.RANDOM_SEED,
    force_reload: bool = False,
) -> tuple[list[QueryItem], list[CorpusItem]]:
    """
    Load SQuAD v1.1 validation split, sample `num_queries` questions,
    and return (queries, corpus).

    The corpus contains *all unique passages* from the validation split
    so retrieval is non-trivial (the agent must find the right context
    among many).

    Args:
        num_queries:  How many Q&A pairs to benchmark on.
        seed:         Random seed for reproducible sampling.
        force_reload: Skip cache and re-download.

    Returns:
        queries : list of QueryItem dicts
        corpus  : list of CorpusItem dicts (deduplicated passages)
    """
    queries_cache = "squad_queries"
    corpus_cache  = "squad_corpus"

    if not force_reload:
        cached_q = _load_cache(queries_cache)
        cached_c = _load_cache(corpus_cache)
        if cached_q is not None and cached_c is not None:
            logger.info(
                f"Loaded from cache: {len(cached_q)} queries, "
                f"{len(cached_c)} corpus docs."
            )
            return cached_q, cached_c

    logger.info("Downloading SQuAD v1.1 validation split from HuggingFace …")
    ds = load_dataset("squad", split="validation", trust_remote_code=False)
    logger.info(f"Full validation set: {len(ds)} examples.")

    # ── Build full corpus (unique passages) ────────────────────────────────
    seen_texts: set[str] = set()
    corpus: list[CorpusItem] = []

    logger.info("Building deduplicated corpus …")
    for row in tqdm(ds, desc="Corpus"):
        text = row["context"].strip()
        if text not in seen_texts:
            seen_texts.add(text)
            corpus.append({
                "doc_id": f"ctx_{len(corpus):05d}",
                "text":   text,
                "title":  row["title"],
            })

    logger.info(f"Unique passages in corpus: {len(corpus)}")

    # ── Sample queries ────────────────────────────────────────────────────
    random.seed(seed)
    all_rows = list(ds)
    if num_queries > len(all_rows):
        logger.warning(
            f"Requested {num_queries} queries but dataset only has "
            f"{len(all_rows)}. Using all."
        )
        num_queries = len(all_rows)

    sampled = random.sample(all_rows, num_queries)

    queries: list[QueryItem] = []
    for i, row in enumerate(tqdm(sampled, desc="Queries")):
        # SQuAD answers field: {"text": [...], "answer_start": [...]}
        answer_texts = row["answers"]["text"]
        queries.append({
            "id":       row["id"],
            "question": row["question"].strip(),
            "context":  row["context"].strip(),
            "answers":  list(set(a.strip() for a in answer_texts)),
            "title":    row["title"],
        })

    logger.info(
        f"Sampled {len(queries)} queries from SQuAD validation set."
    )

    _save_cache(queries, queries_cache)
    _save_cache(corpus,  corpus_cache)

    return queries, corpus


# ── Quick sanity check ────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    qs, corp = load_squad(num_queries=10)
    print(f"\nSample query:\n  Q: {qs[0]['question']}")
    print(f"  A: {qs[0]['answers']}")
    print(f"  Corpus size: {len(corp)}")