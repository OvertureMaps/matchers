# SPDX-License-Identifier: MIT
# Copyright (c) 2026 by the Overture Maps Foundation
"""Compute string and token similarity metrics for place-pair scoring.

Lengths, edit distances, and prefixes count UTF-16 code units to match the
served model. Code points and UTF-16 units only differ for characters outside
the Basic Multilingual Plane, such as emoji.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache

from rapidfuzz.distance import Levenshtein

TOKEN_SIMILARITY_THRESHOLD = 0.9
_UINT32_MASK = 0xFFFFFFFF


def _to_utf16_code_units(text: str) -> str | list[int]:
    """Return ``text`` unchanged if all characters are in the BMP, else its UTF-16 code units."""
    if text.isascii() or max(text) <= "\uffff":
        return text
    return memoryview(text.encode("utf-16-le")).cast("H").tolist()


def _to_comparable_utf16_sequences(
    left: str, right: str
) -> tuple[str, str] | tuple[list[int], list[int]]:
    """Convert both strings to UTF-16 sequences with matching element types."""
    left_units, right_units = _to_utf16_code_units(left), _to_utf16_code_units(right)
    if isinstance(left_units, str) and isinstance(right_units, str):
        return left_units, right_units

    def as_unit_list(units: str | list[int]) -> list[int]:
        return (
            units
            if isinstance(units, list)
            else [ord(character) for character in units]
        )

    return as_unit_list(left_units), as_unit_list(right_units)


def compute_normalized_similarity(left: str | None, right: str | None) -> float:
    """Compute normalized Levenshtein similarity between two strings.

    Treats null as empty and returns 1.0 when both strings are empty.
    """
    left_units, right_units = _to_comparable_utf16_sequences(left or "", right or "")
    longest = max(len(left_units), len(right_units))
    if longest == 0:
        return 1.0
    return 1.0 - Levenshtein.distance(left_units, right_units) / longest


def _compute_shared_prefix_ratio(
    left_units: Sequence[object], right_units: Sequence[object]
) -> float:
    shortest = min(len(left_units), len(right_units))
    shared = 0
    while shared < shortest and left_units[shared] == right_units[shared]:
        shared += 1
    return shared / shortest


def get_string_prefix_score(left: str | None, right: str | None) -> float:
    """Return the shared prefix length divided by the shorter string's length, or 0.0 if either is empty."""
    if left is None or right is None or not left or not right:
        return 0.0
    return _compute_shared_prefix_ratio(*_to_comparable_utf16_sequences(left, right))


def get_string_suffix_score(left: str | None, right: str | None) -> float:
    """Return the shared suffix length divided by the shorter string's length, matching UTF-16 units in reverse."""
    if left is None or right is None or not left or not right:
        return 0.0
    left_units, right_units = _to_comparable_utf16_sequences(left, right)
    return _compute_shared_prefix_ratio(left_units[::-1], right_units[::-1])


# simplification: a per-process memo of token comparisons, bounded by its size.
@lru_cache(maxsize=1 << 16)
def _are_tokens_similar(left_token: str | None, right_token: str | None) -> bool:
    return (
        compute_normalized_similarity(left_token, right_token)
        >= TOKEN_SIMILARITY_THRESHOLD
    )


def compute_fuzzy_jaccard_similarity(
    left_tokens: list[str | None] | None, right_tokens: list[str | None] | None
) -> float:
    """Compute fuzzy Jaccard similarity between two token lists.

    Each left token greedily matches the first unused similar token on the right.
    Treats null as empty, returning 1.0 when both sides are empty and 0.0 when
    only one is.
    """
    left, right = left_tokens or [], right_tokens or []
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    claimed_indices: set[int] = set()
    for token in left:
        for right_index, other_token in enumerate(right):
            if right_index not in claimed_indices and _are_tokens_similar(
                token, other_token
            ):
                claimed_indices.add(right_index)
                break
    shared = len(claimed_indices)
    return shared / (len(left) + len(right) - shared)


def compute_shared_token_ratio(
    left_tokens: list[str | None] | None, right_tokens: list[str | None] | None
) -> float:
    """Return the fraction of matched tokens relative to the shorter token list.

    Each left token greedily matches a similar right token, and each distinct
    right token value can only be matched once. Returns 0.0 if either list is
    null or empty.
    """
    if (
        left_tokens is None
        or right_tokens is None
        or not left_tokens
        or not right_tokens
    ):
        return 0.0
    claimed_tokens: set[str | None] = set()
    for token in left_tokens:
        for other_token in right_tokens:
            if other_token not in claimed_tokens and _are_tokens_similar(
                token, other_token
            ):
                claimed_tokens.add(other_token)
                break
    return len(claimed_tokens) / min(len(left_tokens), len(right_tokens))


def is_token_subset(
    left_tokens: list[str | None] | None, right_tokens: list[str | None] | None
) -> bool:
    """Return True if every token on either side has a similar token on the other, or False if either is empty."""
    if (
        left_tokens is None
        or right_tokens is None
        or not left_tokens
        or not right_tokens
    ):
        return False

    def are_all_tokens_matched(
        source_tokens: list[str | None], target_tokens: list[str | None]
    ) -> bool:
        return all(
            any(
                _are_tokens_similar(source_token, target_token)
                for target_token in target_tokens
            )
            for source_token in source_tokens
        )

    return are_all_tokens_matched(left_tokens, right_tokens) or are_all_tokens_matched(
        right_tokens, left_tokens
    )


def _compute_utf16_string_hash(text: str) -> int:
    hash_value = 0
    for code_unit in memoryview(text.encode("utf-16-le")).cast("H"):
        hash_value = (31 * hash_value + code_unit) & _UINT32_MASK
    return hash_value


def _get_hash_trie_sort_key(token: str) -> tuple[int, ...]:
    """Return the 5-bit-chunk sort key matching hash-trie iteration order for ``token``."""
    hash_value = _compute_utf16_string_hash(token)
    hash_value = (hash_value + (~(hash_value << 9) & _UINT32_MASK)) & _UINT32_MASK
    hash_value ^= hash_value >> 14
    hash_value = (hash_value + (hash_value << 4)) & _UINT32_MASK
    hash_value ^= hash_value >> 10
    return tuple((hash_value >> shift) & 0x1F for shift in range(0, 32, 5))


def _order_distinct_tokens_by_hash_trie(tokens: Iterable[str]) -> list[str]:
    """Return distinct tokens in the iteration order used by the served model.

    Preserves insertion order for up to four tokens and uses hash-trie order for
    larger sets.
    """
    distinct = list(dict.fromkeys(tokens))
    return (
        distinct
        if len(distinct) <= 4
        else sorted(distinct, key=_get_hash_trie_sort_key)
    )


def get_tfidf_overlap(
    left_tokens: list[str | None] | None,
    right_tokens: list[str | None] | None,
    compute_idf: Callable[[str], float],
) -> float:
    """Sum the IDF weights of shared distinct tokens, divided by the smaller set size.

    Sums tokens in ``_order_distinct_tokens_by_hash_trie`` order so
    floating-point rounding matches the served model. Treats null as empty and
    returns 0.0 if either side is empty.
    """
    left_set = _order_distinct_tokens_by_hash_trie(
        token for token in left_tokens or () if token is not None
    )
    right_set = {token for token in right_tokens or () if token is not None}
    smaller = min(len(left_set), len(right_set))
    if smaller == 0:
        return 0.0
    total = 0.0
    for token in left_set:
        if token in right_set:
            total += compute_idf(token)
    return total / smaller


def compute_residual_idf_max(
    left_tokens: list[str | None] | None,
    right_tokens: list[str | None] | None,
    compute_idf: Callable[[str], float],
) -> float:
    """Return the highest IDF among unmatched tokens on either side, or -1.0 if all tokens match."""
    left, right = left_tokens or [], right_tokens or []
    residual = {
        token
        for token in left
        if token is not None
        and not any(_are_tokens_similar(token, other) for other in right)
    } | {
        token
        for token in right
        if token is not None
        and not any(_are_tokens_similar(token, other) for other in left)
    }
    return max(map(compute_idf, residual), default=-1.0)


def compute_website_path_similarity(
    left_urls: list[str | None] | None, right_urls: list[str | None] | None
) -> float:
    """Return the highest path-segment Jaccard similarity across URL pairs with the same host.

    Splits each URL at its first ``/`` into a host and a set of non-empty path
    segments. Returns 1.0 when both paths are empty, 0.0 when only one is empty,
    and -1.0 when the two sides share no host.
    """
    if left_urls is None or right_urls is None or not left_urls or not right_urls:
        return -1.0

    def parse_website_urls(urls: list[str | None]) -> list[tuple[str, set[str]]]:
        parsed: list[tuple[str, set[str]]] = []
        for url in urls:
            if url is not None:
                host, _, path = url.partition("/")
                parsed.append(
                    (host, {segment for segment in path.split("/") if segment})
                )
        return parsed

    best = -1.0
    for left_host, left_segments in parse_website_urls(left_urls):
        for right_host, right_segments in parse_website_urls(right_urls):
            if left_host != right_host:
                continue
            if not left_segments and not right_segments:
                score = 1.0
            elif not left_segments or not right_segments:
                score = 0.0
            else:
                score = len(left_segments & right_segments) / len(
                    left_segments | right_segments
                )
            best = max(best, score)
    return best
