"""Optional, read-only context expansion for retrieved evidence.

This module never changes ranking, scores, or the FAISS index. It returns
neighboring evidence as separate context, preserving the original evidence.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def expand_context(
    retrieved_ids: Sequence[str],
    elements: Mapping[str, Mapping[str, Any]],
    *,
    radius: int = 1,
    max_added: int = 6,
    max_added_characters: int = 1500,
) -> dict[str, Any]:
    """Expand around retrieved IDs by neighboring blocks on the *same page*.

    Args:
        retrieved_ids: Ranked evidence IDs (e.g. "doc:page:8:block:6").
        elements: Index element records, keyed by evidence_id (not element UUID).
        radius: Neighbor block distance; 0 disables expansion.
        max_added: Maximum number of additional context elements.
        max_added_characters: Maximum aggregate characters of added elements.

    Returns:
        A dict containing original `retrieved_ids`, `context_ids`, and
        `context_elements`. `context_ids` excludes the originals, which retain
        their original rank and provenance in the calling retrieval service.
    """
    if radius < 0 or max_added < 0 or max_added_characters < 0:
        raise ValueError("radius and budgets must be non-negative")

    originals = list(dict.fromkeys(retrieved_ids))
    seen = set(originals)
    context_ids: list[str] = []
    context_elements: list[dict[str, Any]] = []
    used_chars = 0

    for evidence_id in originals:
        if evidence_id not in elements:
            continue
        try:
            document_id, location = evidence_id.rsplit(":page:", 1)
            page_str, block_str = location.split(":block:", 1)
            page, block = int(page_str), int(block_str)
        except (ValueError, TypeError):
            continue

        # Closest neighbor first; fixed ordering ensures reproducible results.
        for distance in range(1, radius + 1):
            for block_id in (block - distance, block + distance):
                if block_id < 0:
                    continue
                candidate_id = f"{document_id}:page:{page}:block:{block_id}"
                if candidate_id in seen:
                    continue
                item = elements.get(candidate_id)
                if not item or item.get("evidence_id") != candidate_id:
                    continue
                if item.get("document_id") != document_id:
                    continue
                try:
                    if int(item.get("page")) != page:
                        continue
                except (TypeError, ValueError):
                    continue
                content = item.get("content")
                if not isinstance(content, str) or not content.strip():
                    continue
                if len(context_ids) >= max_added:
                    return {
                        "retrieved_ids": originals,
                        "context_ids": context_ids,
                        "context_elements": context_elements,
                    }
                if used_chars + len(content) > max_added_characters:
                    continue
                seen.add(candidate_id)
                context_ids.append(candidate_id)
                context_elements.append(dict(item))
                used_chars += len(content)

    return {
        "retrieved_ids": originals,
        "context_ids": context_ids,
        "context_elements": context_elements,
    }
