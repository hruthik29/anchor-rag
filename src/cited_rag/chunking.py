from __future__ import annotations

import re

from .types import Chunk, Document

_SENTENCE = re.compile(r"\S.*?(?:[.!?](?=\s)|\n{2,}|\Z)", re.DOTALL)


def _spans(text: str, max_chars: int) -> list[tuple[int, int]]:
    """Sentence spans, hard-splitting any sentence longer than ``max_chars``."""
    spans: list[tuple[int, int]] = []
    for match in _SENTENCE.finditer(text):
        start = match.start()
        end = start + len(match.group().rstrip())
        while end - start > max_chars:
            cut = text.rfind(" ", start + 1, start + max_chars + 1)
            cut = cut if cut > start else start + max_chars
            spans.append((start, cut))
            start = cut
            while start < end and text[start].isspace():
                start += 1
        if start < end:
            spans.append((start, end))
    return spans


def chunk_document(doc: Document, max_chars: int = 1200, overlap: int = 1) -> list[Chunk]:
    """Pack whole sentences into chunks, repeating ``overlap`` sentences between neighbours.

    Offsets are exact, so ``doc.text[c.start:c.end] == c.text`` always holds. Citations
    depend on that to point back at the source.
    """
    if max_chars < 1 or overlap < 0:
        raise ValueError("max_chars must be positive and overlap non-negative")
    spans = _spans(doc.text, max_chars)
    chunks: list[Chunk] = []
    i = 0
    while i < len(spans):
        j = i + 1
        while j < len(spans) and spans[j][1] - spans[i][0] <= max_chars:
            j += 1
        start, end = spans[i][0], spans[j - 1][1]
        chunks.append(
            Chunk(f"{doc.id}#{len(chunks)}", doc.id, doc.title, doc.text[start:end], start, end)
        )
        if j == len(spans):
            break
        i = max(i + 1, j - overlap)
    return chunks
