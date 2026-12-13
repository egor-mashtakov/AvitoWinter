"""Reusable temporal split and Stepik-compatible NDCG@10 evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class NDCGReport:
    ndcg_at_10: float | None
    groups: int
    groups_with_positive_target: int


def temporal_split_masks(
    frame: Any,
    *,
    day_column: str = "day",
    group_column: str = "search_id",
    validation_day: int | None = None,
) -> tuple[Any, Any, int]:
    """Return masks for a last-day holdout and assert queries do not cross it.

    `frame` is a pandas-like table. Use the masks to train on all earlier days and
    validate on the latest day, without splitting rows from the same search.
    """
    days = frame[day_column].astype("int64")
    if len(days) == 0:
        raise ValueError("Нельзя разделить пустой набор данных")

    validation_day = int(days.max()) if validation_day is None else int(validation_day)
    if validation_day not in set(days.unique()):
        raise ValueError(f"validation day {validation_day} is missing from the data")
    train_mask = days < validation_day
    validation_mask = days == validation_day
    if not bool(train_mask.any()) or not bool(validation_mask.any()):
        raise ValueError("Для временной валидации нужны минимум два разных day")

    train_groups = set(frame.loc[train_mask, group_column].unique())
    validation_groups = set(frame.loc[validation_mask, group_column].unique())
    overlap = train_groups.intersection(validation_groups)
    if overlap:
        raise ValueError(
            f"{len(overlap)} search_id попали и в train, и в validation"
        )
    return train_mask, validation_mask, validation_day


def ndcg_at_10(
    targets: Sequence[float], scores: Sequence[float], item_ids: Sequence[str]
) -> float | None:
    """Compute one query's official NDCG@10; return None for an inactive query."""
    if not (len(targets) == len(scores) == len(item_ids)):
        raise ValueError("target, score и item_id должны иметь одинаковую длину")
    if len(targets) == 0 or not any(float(target) > 0 for target in targets):
        return None

    numeric_targets = [float(target) for target in targets]
    numeric_scores = [float(score) for score in scores]
    if any(not math.isfinite(value) or value < 0 for value in numeric_targets):
        raise ValueError("target должен быть конечным неотрицательным числом")
    if any(not math.isfinite(value) for value in numeric_scores):
        raise ValueError("score должен быть конечным числом")

    discounts = [1.0 / math.log2(rank + 2) for rank in range(10)]
    order = sorted(
        range(len(numeric_targets)),
        key=lambda index: (-numeric_scores[index], str(item_ids[index])),
    )[:10]
    ideal_targets = sorted(numeric_targets, reverse=True)[:10]
    dcg = sum(numeric_targets[index] * discounts[rank] for rank, index in enumerate(order))
    idcg = sum(target * discounts[rank] for rank, target in enumerate(ideal_targets))
    return dcg / idcg if idcg else None


def mean_ndcg_at_10(
    groups: Iterable[Iterable[tuple[float, float, str]]],
) -> NDCGReport:
    """Average query NDCG equally, skipping groups with no positive target.

    Each item is `(target, score, item_id)`. `groups` must yield one iterable per
    `search_id`; group ordering does not affect the result.
    """
    all_groups = 0
    active_groups = 0
    ndcg_sum = 0.0
    for group in groups:
        items = list(group)
        all_groups += 1
        value = ndcg_at_10(
            [item[0] for item in items],
            [item[1] for item in items],
            [item[2] for item in items],
        )
        if value is not None:
            ndcg_sum += value
            active_groups += 1
    return NDCGReport(
        ndcg_at_10=ndcg_sum / active_groups if active_groups else None,
        groups=all_groups,
        groups_with_positive_target=active_groups,
    )


def ideal_dcg_at_10(frame: Any, group_column: str = "search_id", target_column: str = "target"):
    """Return the ideal DCG for each query, including zero-gain queries."""
    ideal = frame[[group_column, target_column]].sort_values(
        [group_column, target_column], ascending=[True, False], kind="mergesort"
    )
    rank = ideal.groupby(group_column, sort=False, observed=True).cumcount() + 1
    top = rank <= 10
    discounted_gain = ideal.loc[top, target_column] / np.log2(rank.loc[top] + 1)
    return discounted_gain.groupby(ideal.loc[top, group_column], sort=False, observed=True).sum()


def evaluate_frame(
    frame: Any,
    *,
    score_column: str = "score",
    target_column: str = "target",
    group_column: str = "search_id",
    item_column: str = "item_id",
) -> NDCGReport:
    """Evaluate a pandas-like validation frame using the exact Stepik metric."""
    columns = [group_column, item_column, target_column, score_column]
    ranked = frame[columns].copy()
    scores = ranked[score_column].astype(float)
    targets = ranked[target_column].astype(float)
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("score должен быть конечным числом")
    if not np.isfinite(targets.to_numpy()).all() or (targets < 0).any():
        raise ValueError("target должен быть конечным неотрицательным числом")
    ranked[score_column] = scores
    ranked[target_column] = targets

    group_sizes = ranked.groupby(group_column, sort=False, observed=True).size()
    # The task specifies a lexical item_id tie-break. Do not rely on the input
    # dtype: pandas otherwise orders integer-like IDs numerically.
    ranked["_item_id_lexical"] = ranked[item_column].astype(str)
    ranked = ranked.sort_values(
        [group_column, score_column, "_item_id_lexical"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    ranked["_rank"] = ranked.groupby(group_column, sort=False, observed=True).cumcount() + 1
    top = ranked.loc[ranked["_rank"] <= 10]
    top["_dcg"] = top[target_column] / np.log2(top["_rank"] + 1)
    dcg = top.groupby(group_column, sort=False, observed=True)["_dcg"].sum()

    idcg = ideal_dcg_at_10(ranked, group_column, target_column)
    active = idcg[idcg > 0]
    if active.empty:
        return NDCGReport(None, int(len(group_sizes)), 0)
    ndcg = dcg.reindex(active.index, fill_value=0) / active
    return NDCGReport(float(ndcg.mean()), int(len(group_sizes)), int(len(active)))
