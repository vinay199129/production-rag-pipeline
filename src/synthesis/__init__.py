"""Answer synthesis: prompting, streaming, citation post-processing."""

from src.synthesis.citations import (
    Citation,
    extract_citation_ids,
    strip_invalid_citations,
    used_citations,
)
from src.synthesis.prompt import CitationRef, Prompt, build_prompt
from src.synthesis.stream import (
    CitationEvent,
    DoneEvent,
    SynthEvent,
    TokenEvent,
    stream_answer,
)

__all__ = [
    "Citation",
    "CitationEvent",
    "CitationRef",
    "DoneEvent",
    "Prompt",
    "SynthEvent",
    "TokenEvent",
    "build_prompt",
    "extract_citation_ids",
    "stream_answer",
    "strip_invalid_citations",
    "used_citations",
]
