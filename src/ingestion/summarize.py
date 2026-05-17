"""Document summarization for contextual chunking.

Two strategies:

* **LLM** — one call per document via `litellm` (provider-agnostic). Returns
  a 2-3 sentence summary that captures the paper's topic, methodology, and
  main contribution. Used when an API key is configured and
  ``USE_FAKE_SUMMARIZER`` is false.
* **Extractive fallback** — abstract first, otherwise the first ~600 chars
  of the body. No API call; deterministic; cheap. Always used in tests
  and when no LLM key is available.
"""

from __future__ import annotations

import logging
import textwrap
from typing import TYPE_CHECKING

from src.settings import get_settings

if TYPE_CHECKING:
    from src.ingestion.models import ParsedDocument

log = logging.getLogger(__name__)

_SUMMARY_INSTRUCTION = textwrap.dedent(
    """
    You are summarizing an academic NLP/CL paper for use as retrieval context.

    Write 2-3 sentences (<= 80 words total) that cover:
      1. The research problem being addressed.
      2. The method or approach proposed.
      3. The headline result or contribution.

    Do not start with "This paper". Be concrete. No bullet points.
    """
).strip()


def _extractive_summary(doc: ParsedDocument, *, max_chars: int = 600) -> str:
    """Fallback used when no LLM is configured or summarisation fails."""
    abstract = (doc.meta.abstract or "").strip()
    if abstract:
        return abstract[:max_chars]
    body = doc.markdown.strip()
    return body[:max_chars]


async def summarize(doc: ParsedDocument) -> str:
    """Produce a short contextual summary for ``doc``.

    Returns the extractive fallback whenever the LLM call cannot or
    should not happen (no key, ``USE_FAKE_SUMMARIZER=true``, network error).
    """
    settings = get_settings()
    if settings.use_fake_summarizer:
        return _extractive_summary(doc)

    api_key = settings.anthropic_api_key.get_secret_value()
    if not api_key:
        log.debug("no anthropic key — using extractive summary for %s", doc.meta.source_id)
        return _extractive_summary(doc)

    try:
        import litellm  # heavy import; defer until needed
    except ImportError:
        log.warning("litellm not installed - using extractive fallback")
        return _extractive_summary(doc)

    body = doc.markdown[:12_000]  # cap context window cost
    prompt = f"{_SUMMARY_INSTRUCTION}\n\nTitle: {doc.meta.title}\n\nDocument:\n{body}\n\nSummary:"
    try:
        response = await litellm.acompletion(
            model=settings.llm_summary_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.1,
            timeout=30.0,
            api_key=api_key,
        )
        content: str = response["choices"][0]["message"]["content"].strip()
        return content or _extractive_summary(doc)
    except Exception:
        log.exception("summarisation failed for %s — using extractive fallback", doc.meta.source_id)
        return _extractive_summary(doc)
