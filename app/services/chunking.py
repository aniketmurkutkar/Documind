import re
from dataclasses import dataclass

# Whitespace that follows sentence-ending punctuation, optionally after a closing quote/bracket.
_SENTENCE_GAP = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+")
_WHITESPACE_GAP = re.compile(r"\s+")
# Page header written by PDF extraction ("## Page 3"); later chunks belong to that page.
_PAGE_MARKER = re.compile(r"## Page (\d+)")

# How far (as a fraction of chunk_size) a window edge may move to land on a boundary.
_SNAP_TOLERANCE = 0.2


@dataclass(slots=True)
class TextChunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict


def _closest(positions: list[int], target: int, lo: int, hi: int) -> int | None:
    best = None
    for pos in positions:
        if lo <= pos <= hi and (best is None or abs(pos - target) < abs(best - target)):
            best = pos
    return best


def _snap(candidates: list[list[int]], target: int, lo: int, hi: int) -> int:
    """Return the position closest to target in [lo, hi], trying each candidate list in order."""
    for positions in candidates:
        pos = _closest(positions, target, lo, hi)
        if pos is not None:
            return pos
    return target


def _sliding_windows(paragraph: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Slide a window of about chunk_size characters over the paragraph.

    Window edges snap to the nearest sentence boundary, falling back to whitespace,
    within a tolerance of chunk_size; only unbroken text gets a hard character cut.
    Every window except the last is between chunk_size - tolerance and chunk_size long.
    """
    tolerance = int(chunk_size * _SNAP_TOLERANCE)
    sentence_gaps = [m.span() for m in _SENTENCE_GAP.finditer(paragraph)]
    word_gaps = [m.span() for m in _WHITESPACE_GAP.finditer(paragraph)]
    # A window ends where a gap starts and begins where a gap ends.
    end_candidates = [[s for s, _ in sentence_gaps], [s for s, _ in word_gaps]]
    start_candidates = [[e for _, e in sentence_gaps], [e for _, e in word_gaps]]

    windows: list[str] = []
    start = 0
    while True:
        if len(paragraph) - start <= chunk_size:
            windows.append(paragraph[start:].strip())
            break

        target = start + chunk_size
        end = _snap(end_candidates, target, max(start + 1, target - tolerance), target)
        windows.append(paragraph[start:end].strip())

        target = max(start + 1, end - overlap)
        lo = max(start + 1, target - tolerance)
        hi = max(lo, min(end, target + tolerance))
        start = _snap(start_candidates, target, lo, hi)

    return [w for w in windows if w]


def semantic_like_chunk(
    doc_id: str,
    text: str,
    metadata: dict,
    chunk_size: int,
    overlap: int,
) -> list[TextChunk]:
    """
    Lightweight context-aware chunker.
    Splits by paragraphs first, then applies a sliding window over long paragraphs,
    cutting at sentence or word boundaries rather than mid-word.

    A paragraph that is only a "## Page N" header (as written by PDF extraction) is not
    a chunk itself: it sets metadata["page"] = N on the chunks that follow it.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[TextChunk] = []
    index = 0
    page: int | None = None

    for paragraph in paragraphs:
        marker = _PAGE_MARKER.fullmatch(paragraph)
        if marker:
            page = int(marker.group(1))
            continue
        base = metadata if page is None else {**metadata, "page": page}

        if len(paragraph) <= chunk_size:
            chunks.append(
                TextChunk(
                    chunk_id=f"{doc_id}-{index}",
                    doc_id=doc_id,
                    text=paragraph,
                    metadata={**base, "chunk_strategy": "paragraph"},
                )
            )
            index += 1
            continue

        for window in _sliding_windows(paragraph, chunk_size, overlap):
            chunks.append(
                TextChunk(
                    chunk_id=f"{doc_id}-{index}",
                    doc_id=doc_id,
                    text=window,
                    metadata={**base, "chunk_strategy": "sliding_window"},
                )
            )
            index += 1

    return chunks
