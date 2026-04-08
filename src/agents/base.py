# src/agents/base.py
"""
Base class all agents inherit from.
Defines the common interface and shared Groq client.
"""

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

from groq import Groq, RateLimitError, APIError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

import config

logger = logging.getLogger(__name__)


class AgentResult:
    """Standardised output from any agent."""
    __slots__ = (
        "question", "answer", "retrieved_docs",
        "latency_ms", "input_tokens", "output_tokens",
        "iterations", "metadata",
    )

    def __init__(
        self,
        question: str,
        answer: str,
        retrieved_docs: list[dict],
        latency_ms: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        iterations: int = 1,
        metadata: dict | None = None,
    ):
        self.question       = question
        self.answer         = answer
        self.retrieved_docs = retrieved_docs
        self.latency_ms     = latency_ms
        self.input_tokens   = input_tokens
        self.output_tokens  = output_tokens
        self.iterations     = iterations
        self.metadata       = metadata or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "question":       self.question,
            "answer":         self.answer,
            # ── FIX: include truncated text so retrieval_hit metric works ──
            "retrieved_docs": [
                {
                    "doc_id": d["doc_id"],
                    "title":  d["title"],
                    "score":  d["score"],
                    "text":   d.get("text", "")[:500],  # truncate for storage
                }
                for d in self.retrieved_docs
            ],
            "latency_ms":    round(self.latency_ms, 2),
            "input_tokens":  self.input_tokens,
            "output_tokens": self.output_tokens,
            "iterations":    self.iterations,
            "metadata":      self.metadata,
        }


class BaseAgent(ABC):
    """
    Abstract base class for all agents.
    Provides a shared Groq client and retry-wrapped chat completion helper.
    """

    def __init__(self, name: str):
        self.name   = name
        self.client = Groq(api_key=config.GROQ_API_KEY)
        logger.info(f"Initialised agent: {name}")

    @abstractmethod
    def run(self, question: str) -> AgentResult:
        """Run the agent on a single question and return an AgentResult."""
        ...

    @retry(
        retry=retry_if_exception_type((RateLimitError, APIError)),
        wait=wait_exponential(multiplier=1, min=config.GROQ_RETRY_WAIT, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _chat(
        self,
        messages: list[dict],
        model: str | None = None,
        max_tokens: int = config.MAX_TOKENS,
        temperature: float = config.TEMPERATURE,
        tools: list[dict] | None = None,
    ) -> Any:
        """
        Wrapper around groq.chat.completions.create with automatic retry
        on rate-limit / transient errors.
        """
        kwargs: dict[str, Any] = dict(
            model       = model or config.GENERATION_MODEL,
            messages    = messages,
            max_tokens  = max_tokens,
            temperature = temperature,
        )
        if tools:
            kwargs["tools"]       = tools
            kwargs["tool_choice"] = "auto"

        return self.client.chat.completions.create(**kwargs)

    def _extract_text(self, completion: Any) -> str:
        return completion.choices[0].message.content or ""

    def _token_usage(self, completion: Any) -> tuple[int, int]:
        u = completion.usage
        return u.prompt_tokens, u.completion_tokens