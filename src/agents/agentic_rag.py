# src/agents/agentic_rag.py
"""
Agentic RAG Agent
─────────────────
Uses Groq's tool-calling API so the LLM can:
  • search(query)        — retrieve passages with a custom query
  • refine_search(query) — re-retrieve if the first attempt was poor
  • finalize(answer)     — emit the final answer and stop

Fixes applied vs v1:
  - Passage text truncated to 600 chars in tool results  → avoids 413
  - Conversation history pruned if it grows too long     → avoids 413
  - BadRequestError (400 tool_use_failed) caught and
    answer extracted from failed_generation field        → avoids silent errors
"""

import json
import logging
import re
import time
from typing import Any

import faiss
from groq import BadRequestError

import config
from src.agents.base import BaseAgent, AgentResult
from src.data.preprocessor import retrieve

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

# Truncate each retrieved passage to this many chars in the tool result.
# Keeps token count manageable across multi-turn agentic loops.
MAX_PASSAGE_CHARS = 600

# If the message history exceeds this many characters, prune old tool
# results (keep system + user + last N exchanges only).
MAX_HISTORY_CHARS = 8_000

# ── Tool schemas ──────────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": (
                "Search the knowledge base for passages relevant to a query. "
                "Use this to retrieve context before answering."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to retrieve relevant passages.",
                    },
                    "k": {
                        "type": "integer",
                        "description": "Number of passages to retrieve (1-3).",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "refine_search",
            "description": (
                "Re-search with a refined or alternative query when the initial "
                "search results were not relevant enough."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The refined search query.",
                    },
                    "k": {
                        "type": "integer",
                        "description": "Number of passages to retrieve (1-3).",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finalize",
            "description": (
                "Provide the final answer to the question. "
                "Call this once you have sufficient context."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "The concise final answer to the question.",
                    },
                    "confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                        "description": "Your confidence in this answer.",
                    },
                },
                "required": ["answer"],
            },
        },
    },
]

# ── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an intelligent question-answering agent with access to a knowledge base.

Your workflow:
1. Use the `search` tool to retrieve relevant passages for the question.
2. If the results are not relevant, use `refine_search` with a better query.
3. Once you have enough context, call `finalize` with a concise answer.

Rules:
- Always search before answering — do NOT answer from memory.
- Keep answers short and direct (a few words to one sentence).
- If you cannot find the answer after searching, finalize with "I don't know."
- Never call finalize without searching first.
"""


# ── Helper: extract answer from failed_generation string ─────────────────────

def _extract_from_failed_generation(raw: str) -> str | None:
    """
    When Groq returns a 400 tool_use_failed error, the model's raw generation
    is included in error.failed_generation. Try to pull an answer out of it.

    Handles formats like:
      <function=finalize>{"answer": "...", "confidence": "high"}
      {"answer": "...", "confidence": "high"}
    """
    # Try to find a JSON blob with an "answer" key
    json_pattern = re.search(r'\{[^{}]*"answer"\s*:\s*"([^"]+)"[^{}]*\}', raw)
    if json_pattern:
        try:
            obj = json.loads(json_pattern.group(0))
            return obj.get("answer")
        except json.JSONDecodeError:
            return json_pattern.group(1)  # captured group fallback
    return None


# ── History pruning ───────────────────────────────────────────────────────────

def _prune_history(messages: list[dict]) -> list[dict]:
    """
    If the conversation history is getting too long, remove the oldest
    tool exchange (assistant tool_call + tool result pair) to free tokens.
    Always keeps: system message, first user message, last 2 exchanges.
    """
    total_chars = sum(
        len(str(m.get("content", "") or "")) for m in messages
    )
    if total_chars <= MAX_HISTORY_CHARS:
        return messages

    # Find the first removable tool exchange (index >= 2)
    new_msgs = [messages[0], messages[1]]  # system + user
    exchange_start = None

    for i in range(2, len(messages)):
        role = messages[i].get("role")
        # Skip the first assistant+tool pair to prune it
        if role == "assistant" and messages[i].get("tool_calls") and exchange_start is None:
            exchange_start = i
            continue
        if exchange_start is not None and role == "tool":
            exchange_start = None  # skip this tool result too
            continue
        new_msgs.append(messages[i])

    logger.debug(
        f"[AgenticRAG] Pruned history: {len(messages)} → {len(new_msgs)} messages"
    )
    return new_msgs


# ── Agent ─────────────────────────────────────────────────────────────────────

class AgenticRAGAgent(BaseAgent):
    """
    Agentic RAG: the LLM drives its own retrieval via tool-calling.
    Loops until it calls `finalize` or hits max iterations.
    """

    def __init__(
        self,
        index: faiss.Index,
        corpus: list[dict],
        top_k: int = config.TOP_K,
        max_iterations: int = config.AGENT_MAX_ITERATIONS,
    ):
        super().__init__(name="AgenticRAG")
        self.index          = index
        self.corpus         = corpus
        self.top_k          = top_k
        self.max_iterations = max_iterations

    # ── Main entry point ──────────────────────────────────────────────────────

    def run(self, question: str) -> AgentResult:
        t0 = time.perf_counter()

        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"Question: {question}"},
        ]

        all_docs:      list[dict] = []
        final_answer:  str        = "I don't know."
        confidence:    str        = "low"
        total_in_tok:  int        = 0
        total_out_tok: int        = 0
        iteration:     int        = 0
        done:          bool       = False

        # ── Agentic loop ──────────────────────────────────────────────────────
        for iteration in range(1, self.max_iterations + 1):
            logger.debug(f"[AgenticRAG] Iteration {iteration}/{self.max_iterations}")

            # Prune history before each call to stay within token limits
            messages = _prune_history(messages)

            # ── LLM call with BadRequestError recovery ────────────────────
            try:
                completion = self._chat(
                    messages   = messages,
                    max_tokens = config.AGENT_MAX_TOKENS,
                    tools      = TOOLS,
                )
            except BadRequestError as e:
                # ── FIX: handle tool_use_failed (400) ─────────────────────
                # Groq returns this when the model generates a malformed
                # tool call. Extract the answer from failed_generation.
                err_body = e.response.json() if hasattr(e, "response") else {}
                failed_gen = (
                    err_body.get("error", {}).get("failed_generation", "")
                )
                logger.warning(
                    f"[AgenticRAG] tool_use_failed on iter {iteration}. "
                    f"Attempting recovery from failed_generation …"
                )
                recovered = _extract_from_failed_generation(failed_gen)
                if recovered:
                    final_answer = recovered
                    confidence   = "medium"
                    logger.info(f"[AgenticRAG] Recovered answer: {recovered[:80]}")
                else:
                    # Fall back to a plain (no-tools) call to get an answer
                    try:
                        plain_completion = self._chat(
                            messages   = messages[:-0] + [{
                                "role":    "user",
                                "content": (
                                    "Based on what you have retrieved so far, "
                                    "give a direct short answer to the question. "
                                    "No tool calls — just the answer text."
                                ),
                            }],
                            max_tokens = 200,
                            tools      = None,
                        )
                        final_answer = self._extract_text(plain_completion).strip()
                        confidence   = "low"
                    except Exception:
                        pass
                done = True
                break

            in_tok, out_tok = self._token_usage(completion)
            total_in_tok  += in_tok
            total_out_tok += out_tok

            msg = completion.choices[0].message

            # No tool call → LLM responded directly (shouldn't happen with
            # our system prompt, but handle gracefully)
            if not msg.tool_calls:
                final_answer = (msg.content or "I don't know.").strip()
                done = True
                break

            # Process every tool call in this turn
            for tool_call in msg.tool_calls:
                tool_name = tool_call.function.name
                try:
                    tool_args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    tool_args = {}

                logger.debug(f"[AgenticRAG] Tool: {tool_name}  args={tool_args}")

                # ── search / refine_search ────────────────────────────────
                if tool_name in ("search", "refine_search"):
                    query = tool_args.get("query", question)
                    k     = min(int(tool_args.get("k", self.top_k)), 3)
                    docs  = retrieve(
                        query  = query,
                        k      = k,
                        index  = self.index,
                        corpus = self.corpus,
                    )
                    all_docs.extend(docs)

                    # ── FIX: truncate passage text to avoid 413 ───────────
                    tool_result = self._format_tool_result(docs, query)

                    messages.append({
                        "role":       "assistant",
                        "tool_calls": [tool_call.model_dump()],
                        "content":    None,
                    })
                    messages.append({
                        "role":         "tool",
                        "tool_call_id": tool_call.id,
                        "content":      tool_result,
                    })

                # ── finalize ──────────────────────────────────────────────
                elif tool_name == "finalize":
                    final_answer = tool_args.get("answer", "I don't know.").strip()
                    confidence   = tool_args.get("confidence", "low")
                    messages.append({
                        "role":       "assistant",
                        "tool_calls": [tool_call.model_dump()],
                        "content":    None,
                    })
                    messages.append({
                        "role":         "tool",
                        "tool_call_id": tool_call.id,
                        "content":      "Answer recorded.",
                    })
                    done = True
                    break

                else:
                    logger.warning(f"Unknown tool called: {tool_name}")

            if done:
                break

        latency_ms = (time.perf_counter() - t0) * 1000

        # Deduplicate retrieved docs by doc_id
        seen: set[str] = set()
        unique_docs = []
        for d in all_docs:
            if d["doc_id"] not in seen:
                seen.add(d["doc_id"])
                unique_docs.append(d)

        logger.debug(
            f"[AgenticRAG] Q={question[:60]!r}  "
            f"→ A={final_answer[:60]!r}  "
            f"iters={iteration}  ({latency_ms:.0f}ms)"
        )

        return AgentResult(
            question        = question,
            answer          = final_answer,
            retrieved_docs  = unique_docs,
            latency_ms      = latency_ms,
            input_tokens    = total_in_tok,
            output_tokens   = total_out_tok,
            iterations      = iteration,
            metadata        = {
                "confidence": confidence,
                "top_k":      self.top_k,
                "max_iters":  self.max_iterations,
            },
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _format_tool_result(docs: list[dict], query: str) -> str:
        """
        Format retrieved passages for the tool result message.
        Passages are truncated to MAX_PASSAGE_CHARS to keep token count low.
        """
        if not docs:
            return f"No relevant passages found for: {query!r}"
        parts = [f"Results for: {query!r}\n"]
        for i, doc in enumerate(docs, 1):
            # ── FIX: truncate here ────────────────────────────────────────
            text = doc["text"][:MAX_PASSAGE_CHARS]
            if len(doc["text"]) > MAX_PASSAGE_CHARS:
                text += " …[truncated]"
            parts.append(
                f"[{i}] {doc['title']} (score={doc['score']:.3f})\n{text}"
            )
        return "\n\n".join(parts)