"""Structure-aware Markdown chunker preserving section headings and sliding overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


@dataclass(frozen=True)
class TextChunk:
    """Single overlapping chunk extracted from a Markdown document."""

    chunk_index: int
    section_heading: str
    content: str
    token_count: int


def _split_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    heading = "Overview"
    buffer: list[str] = []

    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            body = "\n".join(buffer).strip()
            if body:
                sections.append((heading, body))
            heading = match.group(2).strip()
            buffer = []
        else:
            buffer.append(line)

    tail = "\n".join(buffer).strip()
    if tail:
        sections.append((heading, tail))

    if not sections and text.strip():
        sections.append(("Overview", text.strip()))
    return sections


def chunk_markdown(
    text: str,
    *,
    chunk_size_words: int = 120,
    overlap_words: int = 25,
) -> list[TextChunk]:
    """Split Markdown into heading-scoped chunks with bounded sliding word overlap."""
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < chunk_size_words")

    step = chunk_size_words - overlap_words
    chunks: list[TextChunk] = []
    index = 0

    for heading, body in _split_sections(text):
        words = body.split()
        if not words:
            continue
        start = 0
        while start < len(words):
            window = words[start : start + chunk_size_words]
            content = " ".join(window).strip()
            if content:
                token_est = max(1, int(round(len(window) * 1.3)))
                chunks.append(
                    TextChunk(
                        chunk_index=index,
                        section_heading=heading,
                        content=content,
                        token_count=token_est,
                    )
                )
                index += 1
            if start + chunk_size_words >= len(words):
                break
            start += step

    return chunks
