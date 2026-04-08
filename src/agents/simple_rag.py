# src/agents/simple_rag.py
"""
Simple RAG Agent
────────────────
Pipeline:
  1. Embed the question
  2. Retrieve top-k passages from FAISS index
  3. Concatenate passages into a context string
  4. Send ONE prompt to the LLM → answer

No iteration, no tool-calling. This is the baseline.
"""

import logging
import time

import faiss

import config
from src.agents.base import BaseAgent, AgentResult
from src.data.preprocessor import retrieve

logger = logging.getLogger(__name__)

# ── Prompt template ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. "
    "Answer the question using ONLY the provided context passages. "
    "Be concise — give the shortest correct answer possible. "
    "If the answer is not in the context, reply with: 'I don't know.'"
)

USER_TEMPLATE = """\
### Context Passages
{context}

### Question
{question}

### Answer (be concise)"""


class SimpleRAGAgent(BaseAgent):
    """
    Single-shot RAG: retrieve → prompt → answer.
    No iteration, no self-reflection, no tool use.
    """

    def __init__(
        self,
        index: faiss.Index,
        corpus: list[dict],
        top_k: int = config.TOP_K,
    ):
        super().__init__(name="SimpleRAG")
        self.index  = index
        self.corpus = corpus
        self.top_k  = top_k

    # ── Main entry point ──────────────────────────────────────────────────────

    def run(self, question: str) -> AgentResult:
        t0 = time.perf_counter()

        # ── Step 1: Retrieve ──────────────────────────────────────────────────
        docs = retrieve(
            query  = question,
            k      = self.top_k,
            index  = self.index,
            corpus = self.corpus,
        )

        # ── Step 2: Build prompt ──────────────────────────────────────────────
        context_block = self._format_context(docs)
        user_msg      = USER_TEMPLATE.format(
            context  = context_block,
            question = question,
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ]

        # ── Step 3: Generate answer ───────────────────────────────────────────
        completion   = self._chat(messages)
        answer       = self._extract_text(completion).strip()
        in_tok, out_tok = self._token_usage(completion)

        latency_ms = (time.perf_counter() - t0) * 1000

        logger.debug(
            f"[SimpleRAG] Q={question[:60]!r}  "
            f"→ A={answer[:60]!r}  ({latency_ms:.0f}ms)"
        )

        return AgentResult(
            question       = question,
            answer         = answer,
            retrieved_docs = docs,
            latency_ms     = latency_ms,
            input_tokens   = in_tok,
            output_tokens  = out_tok,
            iterations     = 1,
            metadata       = {"top_k": self.top_k},
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _format_context(docs: list[dict]) -> str:
        parts = []
        for i, doc in enumerate(docs, 1):
            parts.append(
                f"[Passage {i} | {doc['title']} | score={doc['score']:.3f}]\n"
                f"{doc['text']}"
            )
        return "\n\n".join(parts)