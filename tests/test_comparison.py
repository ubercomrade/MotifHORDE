from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from mimosa.cache import Cache

from motifhorde.comparison import (
    compare_records,
    comparison_sequences,
    deduplicate_pairs,
    filter_similar,
    is_similar,
    sort_pairs,
)
from motifhorde.evaluation import EvaluatedMotif


def _record(model, identifier, metrics=None):
    return EvaluatedMotif(
        model,
        identifier,
        identifier.split(":")[0],
        "odd",
        {},
        metrics or {"auPRC": 0.5, "auROC": 0.5, "pauPRC": 0.5, "pauROC": 0.5},
    )


def test_profile_comparison_returns_stable_jaccard_pairs(pwm_model, sequences):
    query = _record(pwm_model, "q")
    target = _record(replace(pwm_model, name="target"), "t")

    pairs = compare_records(query, [target], sequences, jobs=1)

    assert len(pairs) == 1
    assert pairs[0].query is query
    assert pairs[0].target is target
    assert pairs[0].result.metric == "jaccard"


def test_comparison_sequences_are_fixed_random_set():
    first = comparison_sequences()
    second = comparison_sequences()

    assert len(first) == 10_000
    assert set(np.diff(first.offsets).tolist()) == {100}
    assert set(np.unique(first.data).tolist()) == {0, 1, 2, 3}
    assert first == second


def test_pair_filtering_sorting_and_deduplication(pwm_model, sequences):
    query = _record(pwm_model, "q")
    targets = [_record(replace(pwm_model, name=f"t{i}"), f"t{i}") for i in range(2)]
    pairs = compare_records(query, targets, sequences, jobs=1)

    observed = deduplicate_pairs(
        sort_pairs(filter_similar(pairs, "score", -1), "score")
    )

    assert len(observed) == 1
    assert observed[0].target is targets[0]


def test_direct_mc_is_seeded_and_adjusts_per_query(pwm_model, sequences):
    query = _record(pwm_model, "query")
    targets = [
        _record(replace(pwm_model, name=f"target-{i}"), f"target-{i}") for i in range(2)
    ]
    first = compare_records(
        query, targets, sequences, jobs=1, mc_replicates=3, mc_seed=7
    )
    second = compare_records(
        query, targets, sequences, jobs=1, mc_replicates=3, mc_seed=7
    )
    assert [pair.result.p_value for pair in first] == [
        pair.result.p_value for pair in second
    ]
    for pair in first:
        assert pair.result.p_value == (pair.result.mc_exceedances + 1) / 4
        assert pair.result.adj_p_value >= pair.result.p_value
    assert compare_records(query, [], sequences, jobs=1, mc_replicates=3) == []


def test_cached_comparison_matches_uncached_and_fills_cache(
    tmp_path, pwm_model, sequences
):
    query = _record(pwm_model, "q")
    targets = [_record(replace(pwm_model, name=f"t{i}"), f"t{i}") for i in range(2)]
    cache = Cache(tmp_path / "cache")
    (tmp_path / "cache").mkdir()

    plain = compare_records(query, targets, sequences, jobs=1)
    first = compare_records(query, targets, sequences, jobs=1, cache=cache)
    second = compare_records(query, targets, sequences, jobs=1, cache=cache)

    assert any((tmp_path / "cache").iterdir())
    for a, b, c in zip(plain, first, second, strict=True):
        assert a.result == b.result == c.result


def test_thresholds_are_inclusive():
    pair = SimpleNamespace(result=SimpleNamespace(score=0.9))
    assert is_similar(pair, "score", 0.9)
    pair.result = SimpleNamespace(adj_p_value=0.05)
    assert is_similar(pair, "p-value", 0.05)
