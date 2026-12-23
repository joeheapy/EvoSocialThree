"""
claude.py
Shared helper for calling Claude with a Pydantic schema as structured output.

Every LLM step in the app sends one prompt and expects one JSON object back.
`structured_call` sends the prompt, has the API constrain the reply to the
schema, and returns a validated instance of that schema.

Credentials: ANTHROPIC_API_KEY (from .env), or an `ant auth login` profile.
"""

from __future__ import annotations

from typing import Type, TypeVar

import anthropic
from pydantic import BaseModel

MODEL = "claude-sonnet-5-5"

# Server-side web search (runs on Anthropic's servers); max_uses caps cost per call
WEB_SEARCH_TOOL = {"type": "web_search_20260318", "name": "web_search", "max_uses": 5}
MAX_RESUMES = 5
SEARCH_INSTRUCTION = (
    "Before answering, use the web_search tool to find current, authoritative UK figures "
    "and sources for this task. Base your numbers on what you find, and only cite sources "
    "and URLs that appeared in your search results."
)

T = TypeVar("T", bound=BaseModel)

_client: anthropic.Anthropic | None = None


class ClaudeCallError(RuntimeError):
    """Raised when Claude returns no usable structured output."""


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def structured_call(
    prompt: str,
    schema: Type[T],
    *,
    effort: str = "medium",
    max_tokens: int = 16000,
    web_search: bool = False,
) -> T:
    """Send `prompt` to Claude and return its reply parsed as `schema`.

    With web_search=True Claude can search the web before answering.

    Raises ClaudeCallError if the reply was refused or cut off, and lets the
    SDK's typed errors (anthropic.AuthenticationError, RateLimitError, ...)
    propagate so callers can log what went wrong.
    """
    messages = [{"role": "user", "content": prompt}]
    extra = {"tools": [WEB_SEARCH_TOOL], "system": SEARCH_INSTRUCTION} if web_search else {}
    container_id = None
    searches = 0

    for _ in range(MAX_RESUMES + 1):
        response = _get_client().beta.messages.parse(
            model=MODEL,
            max_tokens=max_tokens,
            output_config={"effort": effort},
            # If a safety classifier declines, the API retries on a fallback model
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=messages,
            output_format=schema,
            **extra,
            **({"container": container_id} if container_id else {}),
        )
        stu = getattr(response.usage, "server_tool_use", None)
        searches += getattr(stu, "web_search_requests", 0) or 0
        if getattr(response, "container", None):
            container_id = response.container.id
        if response.stop_reason != "pause_turn":
            break
        # A long server-side search turn paused: send it back unchanged to resume
        messages.append({"role": "assistant", "content": response.content})
    else:
        raise ClaudeCallError(f"Claude's turn was still paused after {MAX_RESUMES} resumes")

    if web_search:
        print(f"[claude] {schema.__name__}: {searches} web search(es)")

    if response.stop_reason == "refusal":
        details = response.stop_details
        raise ClaudeCallError(
            f"Claude declined the request (category: {getattr(details, 'category', None)})"
        )
    if response.stop_reason == "max_tokens":
        raise ClaudeCallError(
            f"Claude's reply was cut off at max_tokens={max_tokens}; raise the limit"
        )
    if response.parsed_output is None:
        raise ClaudeCallError("Claude returned no structured output")
    return response.parsed_output


def describe_error(e: Exception) -> str:
    """One-line description of an API failure, for server logs."""
    if isinstance(e, anthropic.AuthenticationError):
        return f"Anthropic authentication failed - check ANTHROPIC_API_KEY: {e}"
    if isinstance(e, anthropic.PermissionDeniedError):
        return f"Anthropic API key lacks permission: {e}"
    if isinstance(e, anthropic.NotFoundError):
        return f"Anthropic model or endpoint not found: {e}"
    if isinstance(e, anthropic.RateLimitError):
        return f"Anthropic rate limit hit (after retries): {e}"
    if isinstance(e, anthropic.BadRequestError):
        return f"Bad request to Anthropic API (credit balance, schema or parameters): {e}"
    if isinstance(e, anthropic.APIStatusError):
        return f"Anthropic API error {e.status_code}: {e}"
    if isinstance(e, anthropic.APIConnectionError):
        return f"Could not reach the Anthropic API: {e}"
    return f"{type(e).__name__}: {e}"
