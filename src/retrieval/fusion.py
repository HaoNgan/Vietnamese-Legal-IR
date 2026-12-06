"""Rank-based fusion utilities for retrieval runs."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str] | Mapping[str, object]],
    *,
    k: int = 60,
    candidate_depths: Sequence[int | None] | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """Fuse ranked document IDs with RRF, returning qid-free evaluator rows.

    Each ranking is ordered best-first. Mapping items may provide ``doc_id``;
    their scores are intentionally ignored. Duplicate IDs within a source are
    counted only at their first rank.
    """
    if not isinstance(rankings, Sequence) or isinstance(rankings, (str, bytes)) or not rankings:
        raise ValueError("rankings must be a non-empty sequence")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0):
        raise ValueError("top_k must be a positive integer or None")
    if candidate_depths is None:
        depths = [None] * len(rankings)
    else:
        if len(candidate_depths) != len(rankings):
            raise ValueError("candidate_depths length must match rankings")
        depths = list(candidate_depths)
        if any(d is not None and (isinstance(d, bool) or not isinstance(d, int) or d <= 0) for d in depths):
            raise ValueError("candidate depths must be positive integers or None")

    fused: dict[str, float] = {}
    for ranking, depth in zip(rankings, depths):
        if isinstance(ranking, (str, bytes)):
            raise ValueError("each ranking must be a sequence of document IDs")
        seen: set[str] = set()
        count = 0
        for item in ranking:
            doc_id = item.get("doc_id") if isinstance(item, Mapping) else item
            if doc_id is None:
                raise ValueError("ranking contains an item without a document ID")
            doc_id = str(doc_id)
            if not doc_id:
                raise ValueError("document IDs must be non-empty")
            if doc_id in seen:
                continue
            count += 1
            if depth is not None and count > depth:
                break
            seen.add(doc_id)
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + count)
    ordered = sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))
    if top_k is not None:
        ordered = ordered[:top_k]
    return [{"doc_id": doc_id, "rank": rank, "score": score}
            for rank, (doc_id, score) in enumerate(ordered, start=1)]


def fuse_runs(
    runs: Mapping[str, Mapping[str, Sequence[Mapping[str, object]]]],
    *, k: int = 60,
    candidate_depths: Sequence[int | None] | None = None,
    top_k: int = 100,
) -> dict[str, list[dict]]:
    """Fuse several named qid -> ranked rows runs over their union of qids."""
    if not runs:
        raise ValueError("runs must contain at least one retriever")
    qids = set().union(*(run.keys() for run in runs.values()))
    fused_runs = {}
    for qid in sorted(qids):
        source_rankings = []
        for run in runs.values():
            items = run.get(qid, ())
            source_rankings.append(sorted(items, key=lambda row: int(row["rank"])))
        fused = reciprocal_rank_fusion(source_rankings, k=k,
                                       candidate_depths=candidate_depths, top_k=top_k)
        fused_runs[str(qid)] = [{**row, "qid": str(qid)} for row in fused]
    return fused_runs
