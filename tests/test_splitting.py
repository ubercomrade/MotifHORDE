from __future__ import annotations

import numpy as np
import pytest
from mimosa import EncodedSequences

from motifhorde.splitting import (
    SplitSettings,
    build_splits,
    read_group_table,
    resolve_groups,
)


def _batch(count: int, length: int = 8) -> tuple[list[str], EncodedSequences]:
    rng = np.random.default_rng(count + length)
    names = [f"p{i}" for i in range(count)]
    rows = rng.integers(0, 4, size=(count, length), dtype=np.uint8)
    return names, EncodedSequences.from_rows(rows)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"train_fraction": 0.5, "validation_fraction": 0.2, "test_fraction": 0.2},
        {"seed": -1},
        {"min_eval_peaks": 0},
        {"mode": "bad"},
        {"cv_repeats": 0},
        {"cv_train_fraction": 0.0},
    ],
)
def test_split_settings_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        SplitSettings(**kwargs)


def test_read_group_table_valid_and_invalid(tmp_path):
    path = tmp_path / "groups.tsv"
    path.write_text("# name\tgroup\np0\tg1\np1 g2\n")
    assert read_group_table(path) == {"p0": "g1", "p1": "g2"}

    duplicate = tmp_path / "duplicate.tsv"
    duplicate.write_text("p0\tg1\np0\tg2\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_group_table(duplicate)

    bad = tmp_path / "bad.tsv"
    bad.write_text("p0\tg1\textra\n")
    with pytest.raises(ValueError, match="two columns"):
        read_group_table(bad)

    empty = tmp_path / "empty.tsv"
    empty.write_text("# no rows\n")
    with pytest.raises(ValueError, match="no group"):
        read_group_table(empty)


def test_holdout_splits_are_disjoint_deterministic_and_balanced():
    names, sequences = _batch(200)
    settings = SplitSettings(min_eval_peaks=1, seed=41)

    first = build_splits(names, sequences, settings)
    second = build_splits(names, sequences, settings)
    fold = first.folds[0]

    assert first == second
    assert first.mode == "holdout"
    assert first.group_source == "sequences"
    all_indices = set(fold.train) | set(fold.validation) | set(fold.test)
    assert all_indices == set(range(len(names)))
    assert not set(fold.train) & set(fold.validation)
    assert not set(fold.train) & set(fold.test)
    assert not set(fold.validation) & set(fold.test)
    for observed, expected in zip(
        (len(fold.train), len(fold.validation), len(fold.test)),
        (120, 40, 40),
        strict=True,
    ):
        assert abs(observed - expected) <= 3


def test_coordinate_groups_merge_overlaps_and_explicit_groups_override():
    names = [
        "a::chr1:100-200(+)",
        "b::chr1:150-250(+)",
        "c::chr1:300-400(+)",
        "d::chr2:100-200(-)",
    ]
    rows = np.zeros((4, 8), dtype=np.uint8)
    rows[:, 0] = np.arange(4)
    sequences = EncodedSequences.from_rows(rows)

    keys, source = resolve_groups(names, sequences)
    assert source == "names"
    assert keys[0] == keys[1]
    assert keys[0] != keys[2]
    assert keys[2] != keys[3]

    explicit = {
        names[0]: "g1",
        names[1]: "g2",
        names[2]: "g1",
        names[3]: "g2",
    }
    explicit_keys, explicit_source = resolve_groups(names, sequences, explicit)
    assert explicit_source == "explicit"
    assert explicit_keys[0] == explicit_keys[2]
    assert explicit_keys[1] == explicit_keys[3]
    assert explicit_keys[0] != explicit_keys[1]


def test_explicit_groups_require_complete_coverage_and_duplicates_merge():
    names, sequences = _batch(4)
    with pytest.raises(ValueError, match="--split-groups has no group"):
        resolve_groups(names, sequences, {"p0": "g1"})

    rows = np.tile(np.arange(8, dtype=np.uint8) % 4, (3, 1))
    duplicate_sequences = EncodedSequences.from_rows(rows)
    keys, source = resolve_groups(["x", "y", "z"], duplicate_sequences)
    assert source == "sequences"
    assert keys[0] == keys[1] == keys[2]


def test_group_aware_split_keeps_group_members_together():
    names, sequences = _batch(12)
    groups = {name: f"g{index // 2}" for index, name in enumerate(names)}
    splits = build_splits(
        names,
        sequences,
        SplitSettings(min_eval_peaks=1, seed=5),
        explicit_groups=groups,
    )
    fold = splits.folds[0]
    role_of = {}
    for role, indices in (
        ("train", fold.train),
        ("validation", fold.validation),
        ("test", fold.test),
    ):
        for index in indices:
            role_of[names[index]] = role
    for first in names[::2]:
        paired = names[names.index(first) + 1]
        assert role_of[first] == role_of[paired]


def test_signals_are_validated_and_used_for_stratification():
    names, sequences = _batch(20)
    signals = {name: float(index) for index, name in enumerate(names)}
    splits = build_splits(
        names,
        sequences,
        SplitSettings(min_eval_peaks=1, seed=3),
        signals=signals,
    )
    assert len(splits.folds) == 1
    with pytest.raises(ValueError, match="no split signal"):
        build_splits(
            names, sequences, SplitSettings(min_eval_peaks=1), signals={"p0": 1.0}
        )


def test_auto_falls_back_to_repeated_cv_for_small_batches():
    names, sequences = _batch(10)
    settings = SplitSettings(min_eval_peaks=5, seed=41, cv_repeats=2)

    splits = build_splits(names, sequences, settings)

    assert splits.mode == "cv"
    assert len(splits.folds) == 2
    for fold in splits.folds:
        assert not fold.test
        assert set(fold.train) | set(fold.validation) == set(range(len(names)))
        assert not set(fold.train) & set(fold.validation)

    with pytest.raises(ValueError, match="min_eval_peaks"):
        build_splits(names, sequences, SplitSettings(mode="holdout", min_eval_peaks=5))
