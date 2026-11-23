"""Mimosa profiles or external Tomtom, with stable selection helpers."""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from mimosa import (
    EncodedSequences,
    EmpiricalLogTail,
    AnnotatedResult,
    direct_mc,
    MotifModel,
    adjusted_pvalues,
    compare_many,
)
from mimosa.cache import Cache

PROFILE_METRIC = "jaccard"
PROFILE_ALIGNMENT_VERSION = "circular-jaccard-v1"
DEFAULT_SCORE_COMPARISON_THRESHOLD = 0.9
DEFAULT_PVALUE_COMPARISON_THRESHOLD = 0.05
DEFAULT_MC_REPLICATES = 500
PROFILE_MIN_LOGERR = 4.0
COMPARISON_SEQUENCE_COUNT = 10_000
COMPARISON_SEQUENCE_LENGTH = 100
COMPARISON_SEQUENCE_SEED = 127


@dataclass(frozen=True, slots=True)
class MatchedPair:
    """A backend comparison result retaining the source records.

    query and target stay Any on purpose: MotifModel, EvaluatedMotif, and
    FinalMotif records are all accepted; comparison reads the model and a
    stable identity off each record.
    """

    query: Any
    target: Any
    result: Any


@dataclass(frozen=True, slots=True)
class ComparisonSettings:
    """Validated comparison parameters shared by all pipeline stages."""

    criterion: str
    threshold: float
    mc_replicates: int = DEFAULT_MC_REPLICATES
    mc_seed: int = 127
    search_range: int | None = None
    jobs: int = 1
    cache: Cache | None = None
    backend: str = "mimosa"
    tomtom_command: str | None = None
    tomtom_report: Path | None = None

    def __post_init__(self) -> None:
        if self.backend not in {"mimosa", "tomtom"}:
            raise ValueError("comparison backend must be 'mimosa' or 'tomtom'")
        if self.criterion not in {"score", "p-value"}:
            raise ValueError("comparison criterion must be 'score' or 'p-value'")
        if self.jobs < 1:
            raise ValueError("comparison jobs must be positive")
        if self.backend == "tomtom" and (
            self.search_range is not None or self.cache is not None
        ):
            raise ValueError("Tomtom does not accept a Mimosa search range or cache")
        if self.backend == "mimosa" and self.search_range is None:
            object.__setattr__(self, "search_range", 10)
        if self.search_range is not None and self.search_range < 0:
            raise ValueError("comparison search_range must be non-negative")
        if not isfinite(self.threshold):
            raise ValueError("comparison threshold must be finite")
        if self.criterion == "p-value" and not 0 <= self.threshold <= 1:
            raise ValueError("p-value threshold must lie in [0, 1]")
        if self.backend == "tomtom":
            if self.criterion != "p-value":
                raise ValueError("Tomtom comparison requires criterion 'p-value'")
            if not self.tomtom_command:
                raise ValueError("Tomtom requires a resolved command")
        elif self.tomtom_command is not None or self.tomtom_report is not None:
            raise ValueError("Tomtom command/report require the Tomtom backend")
        if (
            isinstance(self.mc_replicates, bool)
            or not isinstance(self.mc_replicates, int)
            or self.mc_replicates < 1
        ):
            raise ValueError("MC replicates must be a positive integer")
        if (
            isinstance(self.mc_seed, bool)
            or not isinstance(self.mc_seed, int)
            or self.mc_seed < 0
        ):
            raise ValueError("MC seed must be a non-negative integer")

    def compare(
        self, query: Any, targets: Iterable[Any], sequences: EncodedSequences
    ) -> list[MatchedPair]:
        if self.backend == "tomtom":
            return self.compare_batch([query], targets, sequences)[0]
        return compare_records(
            query,
            targets,
            sequences,
            jobs=self.jobs,
            mc_replicates=self.mc_replicates if self.criterion == "p-value" else None,
            mc_seed=self.mc_seed,
            search_range=self.search_range,
            cache=self.cache,
        )

    def compare_batch(
        self,
        queries: Iterable[Any],
        targets: Iterable[Any],
        sequences: EncodedSequences,
        *,
        families: list[list[int]] | None = None,
    ) -> list[list[MatchedPair]]:
        """Complete directed batches; Tomtom BH families are fixed before selection.

        families contains target indices per query. Excluded pairs retain raw
        statistics but have no adjusted p-value and must not be used for selection.
        """
        queries, targets = list(queries), list(targets)
        if self.backend == "mimosa":
            if families is not None:
                raise ValueError("explicit BH families are only supported for Tomtom")
            return [self.compare(query, targets, sequences) for query in queries]
        from .tomtom import append_report, compare_models

        if families is None:
            families = [list(range(len(targets))) for _ in queries]
        if len(families) != len(queries) or any(
            len(indices) != len(set(indices))
            or any(i < 0 or i >= len(targets) for i in indices)
            for indices in families
        ):
            raise ValueError("invalid Tomtom BH families")
        rows = compare_models(
            [_model(query) for query in queries],
            [_model(target) for target in targets],
            sequences,
            self.tomtom_command,
        )
        output = []
        for query, row, indices in zip(queries, rows, families, strict=True):
            adjusted = adjusted_pvalues([row[index].p_value for index in indices])
            for index, value in zip(indices, adjusted, strict=True):
                row[index] = replace(row[index], adj_p_value=float(value))
            output.append(
                [
                    MatchedPair(query, target, result)
                    for target, result in zip(targets, row, strict=True)
                ]
            )
        if self.tomtom_report is not None:
            append_report(
                self.tomtom_report,
                [_identity(query, _model(query)) for query in queries],
                [_identity(target, _model(target)) for target in targets],
                rows,
                families,
            )
        return output


@functools.cache
def comparison_sequences() -> EncodedSequences:
    """Return the fixed random sequences that all motif comparisons run on.

    The set is built once per process, is deterministic, and is independent of
    the input data.
    """
    rng = np.random.default_rng(COMPARISON_SEQUENCE_SEED)
    codes = rng.integers(
        0,
        4,
        size=(COMPARISON_SEQUENCE_COUNT, COMPARISON_SEQUENCE_LENGTH),
        dtype=np.uint8,
    )
    return EncodedSequences.from_rows(codes)


def _model(record: Any) -> MotifModel:
    model = getattr(record, "model", record)
    if not isinstance(model, MotifModel):
        raise TypeError(f"comparison input is not a MotifModel: {type(model).__name__}")
    return model


def _identity(record: Any, model: MotifModel) -> str:
    return str(getattr(record, "id", model.name))


def _named(model: MotifModel, name: str) -> MotifModel:
    return replace(model, name=name)


def compare_records(
    query: Any,
    targets: Iterable[Any],
    sequences: EncodedSequences,
    *,
    jobs: int,
    mc_replicates: int | None = None,
    mc_seed: int = 127,
    search_range: int = 10,
    cache: Cache | None = None,
) -> list[MatchedPair]:
    """Compare one query against targets in stable target order.

    Monte Carlo p-values are adjusted across the supplied targets.
    """
    if jobs < 1:
        raise ValueError("comparison jobs must be positive")
    if search_range < 0:
        raise ValueError("comparison search_range must be non-negative")
    target_records = list(targets)
    query_model = _model(query)
    query_for_mimosa = _named(query_model, _identity(query, query_model))
    target_models = [
        _named(target_model, _identity(record, target_model))
        for record in target_records
        for target_model in [_model(record)]
    ]
    if not target_records:
        return []
    results = compare_many(
        query_for_mimosa,
        target_models,
        sequences,
        search_range=search_range,
        min_logerr=PROFILE_MIN_LOGERR,
        normalization=EmpiricalLogTail(),
        cache=cache,
    )
    if mc_replicates is not None:
        observed, counts, pvalues = direct_mc(
            query_for_mimosa,
            target_models,
            sequences,
            k=mc_replicates,
            seed=mc_seed,
            group="full",
            min_logerr=PROFILE_MIN_LOGERR,
            search_range=search_range,
        )
        if not np.allclose(
            [result.score for result in results], observed[0], atol=1e-6
        ):
            raise ValueError("Mimosa Monte Carlo scores disagree with compare_many")
        adjusted = adjusted_pvalues(pvalues[0])
        results = [
            AnnotatedResult(
                result,
                p_value=float(p),
                adj_p_value=float(adj),
                mc_replicates=mc_replicates,
                mc_exceedances=int(count),
                mc_seed=mc_seed,
                mc_group="full",
                mc_algorithm="sparse",
            )
            for result, p, adj, count in zip(
                results, pvalues[0], adjusted, counts[0], strict=True
            )
        ]
    return [
        MatchedPair(query, target, result)
        for target, result in zip(target_records, results, strict=True)
    ]


def comparison_value(pair: MatchedPair, criterion: str) -> float:
    if criterion == "score":
        return float(pair.result.score)
    if criterion == "p-value":
        value = getattr(pair.result, "adj_p_value", None)
        if value is None:
            raise ValueError(
                "p-value comparison requires an adjusted p-value for this pair"
            )
        return float(value)
    raise ValueError(f"unsupported comparison criterion: {criterion}")


def default_threshold(criterion: str) -> float:
    if criterion == "score":
        return DEFAULT_SCORE_COMPARISON_THRESHOLD
    if criterion == "p-value":
        return DEFAULT_PVALUE_COMPARISON_THRESHOLD
    raise ValueError(f"unsupported comparison criterion: {criterion}")


def is_similar(pair: MatchedPair, criterion: str, threshold: float) -> bool:
    value = comparison_value(pair, criterion)
    return value >= threshold if criterion == "score" else value <= threshold


def filter_similar(
    pairs: Iterable[MatchedPair], criterion: str, threshold: float
) -> list[MatchedPair]:
    return [pair for pair in pairs if is_similar(pair, criterion, threshold)]


def sort_pairs(pairs: Iterable[MatchedPair], criterion: str) -> list[MatchedPair]:
    return sorted(
        pairs,
        key=lambda pair: comparison_value(pair, criterion),
        reverse=criterion == "score",
    )


def deduplicate_pairs(pairs: Iterable[MatchedPair]) -> list[MatchedPair]:
    """Keep one stable query/target matching from already sorted pairs."""
    result = []
    queries: set[str] = set()
    targets: set[str] = set()
    for pair in pairs:
        query_model = _model(pair.query)
        target_model = _model(pair.target)
        query_id = _identity(pair.query, query_model)
        target_id = _identity(pair.target, target_model)
        if query_id in queries or target_id in targets:
            continue
        queries.add(query_id)
        targets.add(target_id)
        result.append(pair)
    return result
