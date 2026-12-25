"""Group-aware deterministic data splits for motif discovery evaluation."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from mimosa import EncodedSequences

_COORDINATE_RE = re.compile(r"^([^:]+):(\d+)-(\d+)(?:\([+-]\))?$")
_DEFAULT_GROUP_SOURCE = "sequences"


@dataclass(frozen=True, slots=True)
class SplitSettings:
    """Validated configuration for train/validation/test or repeated CV splits."""

    train_fraction: float = 0.6
    validation_fraction: float = 0.2
    test_fraction: float = 0.2
    seed: int = 127
    min_eval_peaks: int = 100
    mode: str = "auto"
    cv_repeats: int = 2
    cv_train_fraction: float = 0.8

    def __post_init__(self) -> None:
        fractions = (
            self.train_fraction,
            self.validation_fraction,
            self.test_fraction,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value <= 0
            for value in fractions
        ):
            raise ValueError("split fractions must be positive finite numbers")
        if abs(sum(fractions) - 1.0) > 1e-6:
            raise ValueError("split fractions must sum to 1")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("split seed must be a non-negative integer")
        if (
            isinstance(self.min_eval_peaks, bool)
            or not isinstance(self.min_eval_peaks, int)
            or self.min_eval_peaks < 1
        ):
            raise ValueError("min_eval_peaks must be a positive integer")
        if self.mode not in {"auto", "holdout", "cv"}:
            raise ValueError("split mode must be 'auto', 'holdout' or 'cv'")
        if (
            isinstance(self.cv_repeats, bool)
            or not isinstance(self.cv_repeats, int)
            or self.cv_repeats < 1
        ):
            raise ValueError("cv_repeats must be a positive integer")
        if (
            isinstance(self.cv_train_fraction, bool)
            or not isinstance(self.cv_train_fraction, (int, float))
            or not np.isfinite(self.cv_train_fraction)
            or not 0 < self.cv_train_fraction < 1
        ):
            raise ValueError("cv_train_fraction must lie strictly between 0 and 1")


@dataclass(frozen=True, slots=True)
class SplitFold:
    """Indices of one holdout or cross-validation split."""

    index: int
    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class DataSplits:
    """Deterministic split result for one sequence batch."""

    mode: str
    folds: tuple[SplitFold, ...]
    seed: int
    group_source: str

    @property
    def holdout(self) -> bool:
        return self.mode == "holdout"


def _read_line_fields(line: str) -> list[str]:
    return line.split("\t") if "\t" in line else line.split()


def read_group_table(path: str | Path) -> dict[str, str]:
    """Read a two-column ``name<TAB>group`` mapping for ``--split-groups``."""
    groups: dict[str, str] = {}
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            fields = _read_line_fields(text)
            if len(fields) != 2:
                raise ValueError(
                    f"{path}:{number}: expected exactly two columns (name, group)"
                )
            name, group = fields
            if not name or not group:
                raise ValueError(f"{path}:{number}: empty name or group")
            if name in groups:
                raise ValueError(f"{path}:{number}: duplicate name {name!r}")
            groups[name] = group
    if not groups:
        raise ValueError(f"{path}: no group records found")
    return groups


def _coordinate_interval(name: str) -> tuple[str, int, int] | None:
    if "::" not in name:
        return None
    _, suffix = name.rsplit("::", 1)
    match = _COORDINATE_RE.fullmatch(suffix)
    if match is None:
        return None
    chrom, raw_start, raw_end = match.groups()
    start, end = int(raw_start), int(raw_end)
    if start > end:
        start, end = end, start
    return chrom, start, end


def _coordinate_groups(names: Sequence[str]) -> tuple[list[str], bool]:
    intervals: list[tuple[int, str, int, int]] = []
    for index, name in enumerate(names):
        interval = _coordinate_interval(name)
        if interval is not None:
            chrom, start, end = interval
            intervals.append((index, chrom, start, end))
    if not intervals:
        return [f"sequence:{index}" for index in range(len(names))], False

    parent = {index: index for index, *_ in intervals}

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(first: int, second: int) -> None:
        root_first, root_second = find(first), find(second)
        if root_first != root_second:
            parent[max(root_first, root_second)] = min(root_first, root_second)

    for position, (first_index, first_chrom, first_start, first_end) in enumerate(
        intervals
    ):
        for second_index, second_chrom, second_start, second_end in intervals[
            position + 1 :
        ]:
            if first_chrom == second_chrom and max(first_start, second_start) < min(
                first_end, second_end
            ):
                union(first_index, second_index)

    keys = [f"sequence:{index}" for index in range(len(names))]
    for index, chrom, _, _ in intervals:
        keys[index] = f"coord:{chrom}:{find(index)}"
    return keys, True


def _merge_duplicate_groups(
    group_keys: list[str], sequences: EncodedSequences
) -> list[str]:
    first_key_by_sequence: dict[bytes, str] = {}
    merged: list[str] = []
    for index, key in enumerate(group_keys):
        fingerprint = bytes(np.asarray(sequences[index], dtype=np.uint8).tobytes())
        if fingerprint in first_key_by_sequence:
            merged.append(first_key_by_sequence[fingerprint])
        else:
            first_key_by_sequence[fingerprint] = key
            merged.append(key)
    return merged


def resolve_groups(
    names: Sequence[str],
    sequences: EncodedSequences,
    explicit_groups: Mapping[str, str] | None = None,
    *,
    require_complete: bool = True,
) -> tuple[list[str], str]:
    """Return one group key per sequence and the corresponding source label."""
    if len(names) != len(sequences):
        raise ValueError("sequence name count must match sequence count")

    source: str
    if explicit_groups is not None:
        missing = [name for name in names if name not in explicit_groups]
        if missing and require_complete:
            examples = ", ".join(repr(name) for name in missing[:3])
            raise ValueError(
                f"--split-groups has no group for {len(missing)} sequences "
                f"(for example {examples})"
            )
        if not missing:
            keys = [f"explicit:{explicit_groups[name]}" for name in names]
            source = "explicit"
        else:
            coordinate_keys, has_coordinates = _coordinate_groups(names)
            keys = [
                f"explicit:{explicit_groups[name]}"
                if name in explicit_groups
                else coordinate_keys[index]
                for index, name in enumerate(names)
            ]
            source = "mixed" if has_coordinates else "explicit/sequences"
    else:
        keys, has_coordinates = _coordinate_groups(names)
        source = "names" if has_coordinates else _DEFAULT_GROUP_SOURCE

    return _merge_duplicate_groups(keys, sequences), source


def _resolve_group_scores(
    names: Sequence[str],
    group_keys: Sequence[str],
    signals: Mapping[str, float] | None,
) -> dict[str, float] | None:
    if signals is None:
        return None
    values: list[float] = []
    missing: list[str] = []
    for name in names:
        if name in signals:
            values.append(float(signals[name]))
        elif "::" in name and name.split("::", 1)[0] in signals:
            values.append(float(signals[name.split("::", 1)[0]]))
        else:
            missing.append(name)
    if missing:
        examples = ", ".join(repr(name) for name in missing[:3])
        raise ValueError(
            f"no split signal for {len(missing)} sequences (for example {examples})"
        )
    grouped: dict[str, list[float]] = {}
    for key, value in zip(group_keys, values, strict=True):
        grouped.setdefault(key, []).append(value)
    return {key: float(np.mean(items)) for key, items in grouped.items()}


def _allocate_groups(
    groups: Mapping[str, Sequence[int]],
    fractions: Sequence[float],
    seed: int,
    scores: Mapping[str, float] | None,
) -> list[list[int]]:
    keys = list(groups)
    rng = np.random.default_rng(seed)
    random_rank = {
        key: int(rank) for key, rank in zip(keys, rng.permutation(len(keys)))
    }
    if scores is not None:
        ordered = sorted(keys, key=lambda key: (-scores[key], random_rank[key]))
    else:
        ordered = sorted(keys, key=lambda key: random_rank[key])

    total = sum(len(groups[key]) for key in keys)
    assigned_sizes = [0] * len(fractions)
    buckets: list[list[int]] = [[] for _ in fractions]
    for key in ordered:
        size = len(groups[key])
        deficits = [
            fractions[role] * total - assigned_sizes[role]
            for role in range(len(fractions))
        ]
        role = max(range(len(fractions)), key=lambda index: deficits[index])
        buckets[role].extend(groups[key])
        assigned_sizes[role] += size
    for bucket in buckets:
        bucket.sort()
    return buckets


def _build_holdout(
    groups: Mapping[str, Sequence[int]],
    group_scores: Mapping[str, float] | None,
    settings: SplitSettings,
    group_source: str,
) -> DataSplits:
    train, validation, test = _allocate_groups(
        groups,
        (
            settings.train_fraction,
            settings.validation_fraction,
            settings.test_fraction,
        ),
        settings.seed,
        group_scores,
    )
    return DataSplits(
        "holdout",
        (SplitFold(0, tuple(train), tuple(validation), tuple(test)),),
        settings.seed,
        group_source,
    )


def _build_cv(
    groups: Mapping[str, Sequence[int]],
    group_scores: Mapping[str, float] | None,
    settings: SplitSettings,
    group_source: str,
) -> DataSplits:
    if len(groups) < 2:
        raise ValueError("at least two groups are required for CV splitting")
    folds: list[SplitFold] = []
    for repeat in range(settings.cv_repeats):
        train, validation = _allocate_groups(
            groups,
            (settings.cv_train_fraction, 1.0 - settings.cv_train_fraction),
            settings.seed + 1009 * repeat,
            group_scores,
        )
        if not train or not validation:
            raise ValueError(
                "cross-validation split left an empty train or validation fold"
            )
        folds.append(SplitFold(repeat, tuple(train), tuple(validation)))
    return DataSplits("cv", tuple(folds), settings.seed, group_source)


def build_splits(
    names: Sequence[str],
    sequences: EncodedSequences,
    settings: SplitSettings | None = None,
    *,
    signals: Mapping[str, float] | None = None,
    explicit_groups: Mapping[str, str] | None = None,
    require_complete_groups: bool = True,
) -> DataSplits:
    """Build deterministic group-aware holdout or CV splits."""
    settings = settings or SplitSettings()
    if len(names) != len(sequences):
        raise ValueError("sequence name count must match sequence count")
    if len(names) == 0:
        raise ValueError("cannot split empty sequence batch")
    group_keys, source = resolve_groups(
        names,
        sequences,
        explicit_groups,
        require_complete=require_complete_groups,
    )
    groups: dict[str, list[int]] = {}
    for index, key in enumerate(group_keys):
        groups.setdefault(key, []).append(index)
    group_scores = _resolve_group_scores(names, group_keys, signals)

    if settings.mode == "cv":
        return _build_cv(groups, group_scores, settings, source)
    holdout = _build_holdout(groups, group_scores, settings, source)
    fold = holdout.folds[0]
    if settings.mode == "holdout":
        if (
            len(fold.validation) < settings.min_eval_peaks
            or len(fold.test) < settings.min_eval_peaks
        ):
            raise ValueError(
                "holdout validation/test is smaller than min_eval_peaks; "
                "use mode='auto' or 'cv' or lower min_eval_peaks"
            )
        return holdout
    if (
        len(fold.validation) < settings.min_eval_peaks
        or len(fold.test) < settings.min_eval_peaks
    ):
        return _build_cv(groups, group_scores, settings, source)
    return holdout
