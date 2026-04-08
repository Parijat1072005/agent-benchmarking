# src/data/preprocessor.py
"""
Builds and caches a FAISS vector index from the SQuAD corpus.
Also provides the embed() utility used by both agents at query time.
"""

import logging
import pickle
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

import config
from src.data.loader import CorpusItem

logger = logging.getLogger(__name__)

# ── Globals (lazy-loaded singletons) ──────────────────────────────────────────
_model: SentenceTransformer | None = None
_index: faiss.Index | None = None
_corpus: list[CorpusItem] | None = None

INDEX_PATH  = config.CACHE_DIR / "faiss.index"
CORPUS_PATH = config.CACHE_DIR / "faiss_corpus.pkl"


# ── Embedding model ───────────────────────────────────────────────────────────

def get_embedding_model() -> SentenceTransformer:
    """Return (or lazily load) the sentence-transformer embedding model."""
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {config.EMBEDDING_MODEL}")
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def embed(texts: list[str]) -> np.ndarray:
    """
    Embed a list of texts → float32 array of shape (N, EMBEDDING_DIM).
    Normalised to unit length for cosine similarity via inner product.
    """
    model = get_embedding_model()
    vecs = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")
    return vecs


# ── Index building ────────────────────────────────────────────────────────────

def build_index(
    corpus: list[CorpusItem],
    force_rebuild: bool = False,
    batch_size: int = 256,
) -> tuple[faiss.Index, list[CorpusItem]]:
    """
    Build (or load from cache) a FAISS flat IP index over the corpus.

    Returns:
        index  : faiss.IndexFlatIP
        corpus : same corpus list (for id → text lookup)
    """
    global _index, _corpus

    if not force_rebuild and INDEX_PATH.exists() and CORPUS_PATH.exists():
        logger.info("Loading FAISS index from cache …")
        _index = faiss.read_index(str(INDEX_PATH))
        with open(CORPUS_PATH, "rb") as f:
            _corpus = pickle.load(f)
        logger.info(f"Loaded index with {_index.ntotal} vectors.")
        return _index, _corpus

    logger.info(f"Building FAISS index over {len(corpus)} passages …")
    index = faiss.IndexFlatIP(config.EMBEDDING_DIM)

    all_texts = [doc["text"] for doc in corpus]
    all_vecs: list[np.ndarray] = []

    for start in tqdm(
        range(0, len(all_texts), batch_size),
        desc="Embedding corpus",
    ):
        batch = all_texts[start : start + batch_size]
        vecs  = embed(batch)
        all_vecs.append(vecs)

    matrix = np.vstack(all_vecs)
    index.add(matrix)
    logger.info(f"Index built: {index.ntotal} vectors, dim={config.EMBEDDING_DIM}")

    # Cache to disk
    faiss.write_index(index, str(INDEX_PATH))
    with open(CORPUS_PATH, "wb") as f:
        pickle.dump(corpus, f)
    logger.info(f"Index cached → {INDEX_PATH}")

    _index  = index
    _corpus = corpus
    return index, corpus


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve(
    query: str,
    k: int = config.TOP_K,
    index: faiss.Index | None = None,
    corpus: list[CorpusItem] | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve the top-k most relevant passages for a query.

    Returns:
        list of dicts with keys: doc_id, text, title, score
    """
    idx   = index  or _index
    corp  = corpus or _corpus

    if idx is None or corp is None:
        raise RuntimeError(
            "Index not built yet. Call build_index() first."
        )

    q_vec = embed([query])                           # (1, D)
    scores, indices = idx.search(q_vec, k)           # (1, k)

    results = []
    for score, i in zip(scores[0], indices[0]):
        if i < 0:
            continue
        doc = corp[i]
        results.append({
            "doc_id": doc["doc_id"],
            "text":   doc["text"],
            "title":  doc["title"],
            "score":  float(score),
        })
    return results


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.data.loader import load_squad

    _, corpus = load_squad(num_queries=100)
    index, corp = build_index(corpus)

    results = retrieve("Who invented the telephone?", k=3, index=index, corpus=corp)
    for r in results:
        print(f"[{r['score']:.3f}] {r['title']}: {r['text'][:120]} …")
