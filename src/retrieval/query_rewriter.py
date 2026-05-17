"""Query rewriter — HyDE expansion + decomposition.

Two helpers, both with graceful fallbacks so the retrieval pipeline
works end-to-end without any API keys (tests, CI, demos):

* :func:`expand_for_vector` — HyDE: ask the LLM for a hypothetical
  answer paragraph; the embedding of that answer often retrieves better
  than the embedding of the raw question. Falls back to the original
  query when ``USE_FAKE_REWRITER`` is set or no Anthropic key exists.
* :func:`decompose` — break a multi-hop or compound question into a
  small list of sub-questions to issue independently. Falls back to the
  original question wrapped in a single-element list.
"""

from __future__ import annotations

import logging
import textwrap

from src.settings import get_settings

log = logging.getLogger(__name__)


_HYDE_PROMPT = textwrap.dedent(
    """
    You are helping a retrieval system find passages from academic NLP/CL papers.

    For the question below, write a single, dense paragraph (60-120 words) that
    *would plausibly appear in a paper that answers it*. Use technical vocabulary
    and concrete details. Do not hedge ("it depends"); commit to a plausible
    answer even if you are uncertain.

    Question: {question}

    Hypothetical answer paragraph:
    """
).strip()


_DECOMPOSE_PROMPT = textwrap.dedent(
    """
    Break the question below into between 1 and 4 atomic sub-questions, each on
    its own line, with no numbering and no bullets. If the question is already
    atomic, return it unchanged on a single line.

    Question: {question}

    Sub-questions:
    """
).strip()


def _llm_unavailable() -> bool:
    settings = get_settings()
    if settings.use_fake_rewriter:
        return True
    return not settings.anthropic_api_key.get_secret_value()


async def _call_llm(prompt: str, *, max_tokens: int) -> str | None:
    settings = get_settings()
    try:
        import litellm
    except ImportError:
        log.warning("litellm not installed - rewriter falling back")
        return None
    try:
        response = await litellm.acompletion(
            model=settings.llm_summary_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.2,
            timeout=20.0,
            api_key=settings.anthropic_api_key.get_secret_value(),
        )
        content: str = response["choices"][0]["message"]["content"].strip()
        return content or None
    except Exception:
        log.exception("rewriter LLM call failed")
        return None


async def expand_for_vector(query: str) -> str:
    """Return a HyDE expansion suitable for embedding-based retrieval.

    Falls back to ``query`` unchanged when no LLM is available.
    """
    q = (query or "").strip()
    if not q or _llm_unavailable():
        return q
    out = await _call_llm(_HYDE_PROMPT.format(question=q), max_tokens=200)
    return out or q


async def decompose(query: str) -> list[str]:
    """Return a list of sub-questions (always at least one)."""
    q = (query or "").strip()
    if not q:
        return []
    if _llm_unavailable():
        return [q]
    raw = await _call_llm(_DECOMPOSE_PROMPT.format(question=q), max_tokens=200)
    if not raw:
        return [q]
    subs = [line.strip(" -*•\t") for line in raw.splitlines()]
    subs = [s for s in subs if s]
    return subs or [q]
