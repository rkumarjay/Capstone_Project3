"""Model construction and response handling, shared by the planner and the tools."""
from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel

from .config import LLM_MODEL, has_api_key


class UsageMeter(BaseCallbackHandler):
    """Counts model calls and tokens across a process.

    Attached to every model this project builds, so `scripts/run_eval.py` can
    report what a run actually cost instead of leaving it to be discovered on
    the billing page. QAEvalChain calls the model directly rather than through
    `invoke_text`, so the count has to live on the client, not on our wrapper.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def on_llm_start(self, *args, **kwargs) -> None:
        self.calls += 1

    def on_llm_end(self, response, **kwargs) -> None:
        for generations in getattr(response, "generations", []) or []:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None),
                                "usage_metadata", None) or {}
                self.input_tokens += usage.get("input_tokens", 0) or 0
                self.output_tokens += usage.get("output_tokens", 0) or 0

    def reset(self) -> None:
        self.calls = self.input_tokens = self.output_tokens = 0

    def as_dict(self) -> dict:
        return {"model_calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens}

    def summary(self) -> str:
        return (f"{self.calls} model call(s), "
                f"{self.input_tokens:,} in / {self.output_tokens:,} out tokens")


USAGE = UsageMeter()


def build_llm(model: str | None = None, **kwargs) -> BaseChatModel:
    """Construct the chat model.

    Note: Claude Opus 5 rejects sampling parameters (temperature/top_p/top_k),
    so none are passed here.
    """
    from langchain_anthropic import ChatAnthropic

    if not has_api_key():
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or run CareCompass in deterministic mode."
        )
    kwargs.setdefault("max_tokens", 2048)
    # Every model built here reports into the shared meter.
    kwargs.setdefault("callbacks", [USAGE])
    return ChatAnthropic(model=model or LLM_MODEL, **kwargs)


def message_text(message: Any) -> str:
    """Flatten an AIMessage's content to plain text.

    Thinking-capable models return a list of content blocks rather than a
    string, so reading `.content` directly is not safe.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts).strip()
    return str(content).strip()


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(text: str) -> dict | None:
    """Pull the first JSON object out of a model reply.

    Models occasionally wrap JSON in a fence or a sentence of preamble despite
    being told not to, so the raw string is tried first and a regex second.
    """
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[-1] if "\n" in text else text
    match = _JSON_RE.search(text)
    for candidate in (text, match.group(0) if match else None):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def invoke_text(llm: BaseChatModel, prompt: str) -> str:
    """One-shot prompt -> text, with the content-block flattening applied."""
    return message_text(llm.invoke(prompt))
