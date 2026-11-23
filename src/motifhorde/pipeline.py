"""Bootstrap, comparison, selection, and portable output orchestration."""

from __future__ import annotations

import itertools
from importlib.metadata import version
import json
import os
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeVar

import numpy as np
from mimosa import (
    EncodedSequences,
    MotifModel,
    read_fasta,
    write_model,
)
from mimosa.cache import Cache
from mimosa.io import sequence_fingerprint

from .comparison import (
    ComparisonSettings,
    DEFAULT_MC_REPLICATES,
    MatchedPair,
    comparison_sequences,
    comparison_value,
    default_threshold,
    deduplicate_pairs,
    filter_similar,
    is_similar,
    sort_pairs,
)
from .discovery import MotifDiscoveryTool
from .evaluation import (
    EvaluatedMotif,
    Bootstrapper,
    PerformanceEvaluator,
    VALIDATION_METRICS,
)
from .io import reconstruct_meme_counts, write_meme
from .tomtom import TOMTOM_OPTIONS, tomtom_command as resolve_tomtom, tomtom_version

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class FinalMotif:
    """A full-data model promoted from a bootstrap pair with its metrics."""

    model: MotifModel
    name: str
    params: MappingProxyType
    metrics: MappingProxyType

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))
        object.__setattr__(
            self,
            "metrics",
            MappingProxyType(
                {key: float(value) for key, value in self.metrics.items()}
            ),
        )


class DeNovoPipeline:
    """Run the MotifHORDE parameter-selection workflow."""

    def __init__(
        self,
        discovery_tool: MotifDiscoveryTool,
        evaluator: PerformanceEvaluator,
        comparison_criterion: str | None = None,
        comparison_threshold: float | None = None,
        mimosa_mc_replicates: int | None = None,
        mimosa_mc_seed: int | None = None,
        fpr_threshold: float = 0.001,
        number_of_motifs: int = 5,
        jobs: int = 1,
        seed: int | None = None,
        mimosa_search_range: int | None = None,
        comparison_backend: str = "mimosa",
        tomtom_command: str | None = None,
    ) -> None:
        if number_of_motifs < 1:
            raise ValueError("number_of_motifs must be positive")
        if not np.isfinite(fpr_threshold) or not 0 <= fpr_threshold <= 1:
            raise ValueError("fpr_threshold must be finite and lie in [0, 1]")
        if comparison_backend == "tomtom" and (
            mimosa_mc_replicates is not None
            or mimosa_mc_seed is not None
            or mimosa_search_range is not None
        ):
            raise ValueError("Tomtom does not accept Mimosa MC options or search range")
        if comparison_criterion is None:
            comparison_criterion = (
                "p-value" if comparison_backend == "tomtom" else "score"
            )
        mimosa_search_range = 10 if mimosa_search_range is None else mimosa_search_range
        if comparison_criterion != "p-value" and (
            mimosa_mc_replicates is not None or mimosa_mc_seed is not None
        ):
            raise ValueError("Mimosa MC options require p-value comparison")
        self.comparison = ComparisonSettings(
            criterion=comparison_criterion,
            threshold=(
                default_threshold(comparison_criterion)
                if comparison_threshold is None
                else float(comparison_threshold)
            ),
            mc_replicates=DEFAULT_MC_REPLICATES
            if mimosa_mc_replicates is None
            else mimosa_mc_replicates,
            mc_seed=127 if mimosa_mc_seed is None else mimosa_mc_seed,
            search_range=mimosa_search_range
            if comparison_backend == "mimosa"
            else None,
            jobs=jobs,
            backend=comparison_backend,
            tomtom_command=(
                resolve_tomtom(tomtom_command)
                if comparison_backend == "tomtom"
                else tomtom_command
            ),
        )
        self.discovery_tool = discovery_tool
        self.evaluator = evaluator
        self.fpr_threshold = fpr_threshold
        self.number_of_motifs = number_of_motifs
        self.seed = seed
        self.comparison_metadata: dict[str, Any] = {}

    def run(
        self,
        foreground_path: str,
        background_path: str,
        promoters_path: str,
        output_dir: str,
        discovery_params: dict[str, Iterable[Any]],
        metric: str,
    ) -> None:
        if metric not in VALIDATION_METRICS:
            raise ValueError(f"unsupported validation metric: {metric}")
        self.comparison_metadata = {
            "backend": self.comparison.backend,
            "criterion": self.comparison.criterion,
            "threshold": self.comparison.threshold,
            "sequence_fingerprint": sequence_fingerprint(comparison_sequences()),
        }
        if self.comparison.backend == "tomtom":
            self.comparison_metadata.update(
                {
                    "contract_version": 1,
                    "command": self.comparison.tomtom_command,
                    "version": tomtom_version(self.comparison.tomtom_command),
                    "options": list(TOMTOM_OPTIONS),
                    "projection": "top-10%-best-per-sequence;strands=best;pseudocount=0.25",
                    "report": "comparisons.jsonl (relative to motifs directory)",
                    "correction": "BH via mimosa.adjusted_pvalues; Tomtom q-value is diagnostic",
                    "families": {
                        "nonredundant": "per query over all higher-ranked items before greedy selection",
                        "bootstrap": "per odd query over all selected even targets per parameter group",
                        "final_assignment": "per full-data query over all unique matched odd/even targets per parameter group",
                    },
                }
            )
        else:
            self.comparison_metadata.update(
                {
                    "mimosa_version": version("mimosa-tool"),
                    "metric": "jaccard",
                    "min_logerr": 4.0,
                    "search_range": self.comparison.search_range,
                    "normalization": "EmpiricalLogTail",
                    "correction": "per-query BH",
                    "families": {
                        "nonredundant": "per query over already retained targets",
                        "bootstrap": "per odd query over all selected even targets per parameter group",
                        "final_assignment": "separate singleton families for odd and even targets",
                    },
                    "mc_replicates": self.comparison.mc_replicates
                    if self.comparison.criterion == "p-value"
                    else None,
                    "mc_seed": self.comparison.mc_seed
                    if self.comparison.criterion == "p-value"
                    else None,
                    "mc_method": "mimosa-direct-mc-v2"
                    if self.comparison.criterion == "p-value"
                    else None,
                    "mc_randomized": "query"
                    if self.comparison.criterion == "p-value"
                    else None,
                    "mc_group": "full"
                    if self.comparison.criterion == "p-value"
                    else None,
                }
            )
        paths = self._prepare_output_dirs(output_dir)
        peaks, peak_names = self._read_sequences(foreground_path)
        background, background_names = self._read_sequences(background_path)
        promoters, _ = self._read_sequences(promoters_path)
        profile_sequences = comparison_sequences()

        records = Bootstrapper(
            self.discovery_tool,
            self.evaluator,
            output_dir,
            jobs=self.comparison.jobs,
            seed=self.seed,
        ).run(
            peaks,
            background,
            self.number_of_motifs,
            self.fpr_threshold,
            discovery_params,
            peak_names,
            background_names,
        )
        self._save_bootstrap(records, paths["bootstrap"])
        cache_context = (
            tempfile.TemporaryDirectory(prefix="profile_cache_", dir=paths["root"])
            if self.comparison.backend == "mimosa"
            else nullcontext(None)
        )
        with cache_context as cache_dir:
            comparison = replace(
                self.comparison,
                cache=Cache(cache_dir) if cache_dir is not None else None,
                tomtom_report=(
                    paths["motifs"] / "comparisons.jsonl"
                    if self.comparison.backend == "tomtom"
                    else None
                ),
            )
            match_groups = self._compare_bootstrap_motifs(
                records, discovery_params, profile_sequences, metric, comparison
            )
            final_motifs = self._select_final_motifs(
                match_groups,
                profile_sequences,
                promoters,
                foreground_path,
                background_path,
                output_dir,
                metric,
                comparison,
            )
            final_motifs = _select_nonredundant(
                [(motif.model, motif.metrics[metric], motif) for motif in final_motifs],
                profile_sequences,
                comparison,
            )
        self._save_results(final_motifs, paths["motifs"], promoters, metric)

    def _prepare_output_dirs(self, output_dir: str) -> dict[str, Path]:
        root = Path(output_dir) / self.discovery_tool.name
        result = {
            "root": root,
            "bootstrap": root / "bootstrap",
            "motifs": root / "motifs",
        }
        conflicts = [
            result["bootstrap"] / "statistics.json",
            result["motifs"] / "statistics.json",
            result["motifs"] / "comparisons.jsonl",
            result["motifs"] / "models" / "all_motifs_in_pfm_form.meme",
        ]
        for model_dir in (result["bootstrap"] / "models", result["motifs"] / "models"):
            if model_dir.exists() and any(model_dir.iterdir()):
                conflicts.append(model_dir)
        task_dir = result["bootstrap"] / "tasks"
        if task_dir.exists() and any(task_dir.iterdir()):
            conflicts.append(task_dir)
        existing = next((path for path in conflicts if path.exists()), None)
        if existing is not None:
            raise FileExistsError(f"MotifHORDE output already exists: {existing}")
        for path in result.values():
            path.mkdir(parents=True, exist_ok=True)
        return result

    @staticmethod
    def _read_sequences(path: str) -> tuple[EncodedSequences, tuple[str, ...]]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"FASTA file not found: {path}")
        return read_fasta(path)

    def _save_bootstrap(self, records: list[EvaluatedMotif], result_dir: Path) -> None:
        models_dir = result_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        entries = []
        paths = []
        for record in records:
            relative = Path("models") / _safe_name(record.id)
            target = result_dir / relative
            _check_new_path(target)
            paths.append(target)
            entries.append(
                {
                    "id": record.id,
                    "model": relative.as_posix(),
                    "name": record.model.name,
                    "split": record.split,
                    "params": dict(record.params),
                    "metrics": dict(record.metrics),
                }
            )
        for target, record in zip(paths, records, strict=True):
            write_model(target, record.model)
        _write_statistics(
            result_dir / "statistics.json",
            self.discovery_tool.name,
            entries,
            self.comparison_metadata,
        )

    def _compare_bootstrap_motifs(
        self,
        records: list[EvaluatedMotif],
        discovery_params: dict[str, Iterable[Any]],
        sequences: EncodedSequences,
        metric: str,
        comparison: ComparisonSettings,
    ) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        for params in _iter_param_grid(discovery_params):
            splits: list[list[EvaluatedMotif]] = []
            for split in ("odd", "even"):
                split_records = [
                    record
                    for record in records
                    if record.split == split and dict(record.params) == params
                ]
                if not split_records:
                    continue
                splits.append(
                    _select_nonredundant(
                        [
                            (record.model, record.metrics.get(metric, 0.0), record)
                            for record in split_records
                        ],
                        sequences,
                        comparison,
                    )
                )
            if len(splits) < 2:
                continue
            odd, even = splits
            pairs: list[MatchedPair] = []
            for row in comparison.compare_batch(odd, even, sequences):
                pairs.extend(row)
            pairs = deduplicate_pairs(
                sort_pairs(
                    filter_similar(
                        pairs,
                        comparison.criterion,
                        comparison.threshold,
                    ),
                    comparison.criterion,
                )
            )
            if pairs:
                groups.append({"params": params, "pairs": pairs})
        return groups

    def _select_final_motifs(
        self,
        match_groups: list[dict[str, Any]],
        sequences: EncodedSequences,
        promoters: EncodedSequences,
        foreground_path: str,
        background_path: str,
        output_dir: str,
        metric: str,
        comparison: ComparisonSettings,
    ) -> list[FinalMotif]:
        criterion = comparison.criterion
        threshold = comparison.threshold
        final: list[FinalMotif] = []
        for group in match_groups:
            params = dict(group["params"])
            with _temporary_discovery_dir(
                output_dir, self.discovery_tool.name
            ) as work_dir:
                full_motifs = self.discovery_tool.discover(
                    foreground_path,
                    background_path,
                    work_dir,
                    number_of_motifs=self.number_of_motifs * 2,
                    **params,
                )
            assigned: set[int] = set()
            pairs = sorted(
                group["pairs"],
                key=lambda pair: _average_metric(pair, metric),
                reverse=True,
            )
            tomtom_rows = None
            target_indices = {}
            if comparison.backend == "tomtom":
                targets = []
                for pair in pairs:
                    for record in (pair.query, pair.target):
                        if id(record) not in target_indices:
                            target_indices[id(record)] = len(targets)
                            targets.append(record)
                tomtom_rows = comparison.compare_batch(full_motifs, targets, sequences)
            for pair in pairs:
                candidates = []
                for index, model in enumerate(full_motifs):
                    if index in assigned:
                        continue
                    if tomtom_rows is None:
                        odd = comparison.compare(model, [pair.query], sequences)[0]
                        even = comparison.compare(model, [pair.target], sequences)[0]
                    else:
                        odd = tomtom_rows[index][target_indices[id(pair.query)]]
                        even = tomtom_rows[index][target_indices[id(pair.target)]]
                    if is_similar(odd, criterion, threshold) and is_similar(
                        even, criterion, threshold
                    ):
                        candidates.append(
                            (
                                (
                                    comparison_value(odd, criterion)
                                    + comparison_value(even, criterion)
                                )
                                / 2.0,
                                index,
                                model,
                            )
                        )
                if not candidates:
                    continue
                best = (
                    min(candidates, key=lambda item: item[0])
                    if criterion == "p-value"
                    else max(candidates, key=lambda item: item[0])
                )
                assigned.add(best[1])
                final.append(
                    FinalMotif(
                        model=best[2],
                        name=best[2].name,
                        params=params,
                        metrics=_average_metrics(pair),
                    )
                )
        return final

    def _save_results(
        self,
        records: list[FinalMotif],
        result_dir: Path,
        promoters: EncodedSequences,
        metric: str,
    ) -> None:
        ordered = sorted(records, key=lambda item: item.metrics[metric], reverse=True)
        models_dir = result_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        paths = [
            models_dir / f"rank_{rank:03d}_{_safe_name(record.name)}"
            for rank, record in enumerate(ordered, start=1)
        ]
        meme_path = models_dir / "all_motifs_in_pfm_form.meme"
        stats_path = result_dir / "statistics.json"
        for path in [*paths, meme_path, stats_path]:
            _check_new_path(path)

        projections = [
            reconstruct_meme_counts(record.model, promoters) for record in ordered
        ]
        write_meme(
            [counts for counts, _ in projections],
            [
                (record.name, record.model.motif_length, nsites)
                for record, (_, nsites) in zip(ordered, projections, strict=True)
            ],
            meme_path,
        )
        entries = []
        for rank, (path, record) in enumerate(
            zip(paths, ordered, strict=True), start=1
        ):
            write_model(path, record.model)
            entries.append(
                {
                    "rank": rank,
                    "model": path.relative_to(result_dir).as_posix(),
                    "name": record.name,
                    "params": dict(record.params),
                    "metrics": dict(record.metrics),
                }
            )
        _write_statistics(
            stats_path, self.discovery_tool.name, entries, self.comparison_metadata
        )


def _temporary_discovery_dir(output_dir: str, tool: str) -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(
        prefix="full_", dir=os.path.join(output_dir, tool)
    )


def _check_new_path(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {path}")


def _write_statistics(
    path: Path, tool: str, motifs: list[dict[str, Any]], comparison: dict[str, Any]
) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool": tool,
                "motifs": motifs,
                "comparison": comparison,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _safe_name(name: str) -> str:
    return name.replace("/", "_").replace("\\", "_").replace(":", "-")


def _iter_param_grid(
    discovery_params: dict[str, Iterable[Any]],
) -> Iterator[dict[str, Any]]:
    keys = list(discovery_params)
    values = [tuple(discovery_params[key]) for key in keys]
    for combination in itertools.product(*values):
        yield dict(zip(keys, combination, strict=True))


def _average_metrics(pair: MatchedPair) -> dict[str, float]:
    return {
        metric: (float(pair.query.metrics[metric]) + float(pair.target.metrics[metric]))
        / 2.0
        for metric in VALIDATION_METRICS
    }


def _average_metric(pair: MatchedPair, metric: str) -> float:
    return (
        float(pair.query.metrics[metric]) + float(pair.target.metrics[metric])
    ) / 2.0


def _select_nonredundant(
    items: Sequence[tuple[MotifModel, float, T]],
    sequences: EncodedSequences,
    settings: ComparisonSettings,
) -> list[T]:
    """Greedily keep best-scoring items dissimilar to every kept item."""
    ordered = sorted(items, key=lambda entry: entry[1], reverse=True)
    if settings.backend == "tomtom":
        rows = settings.compare_batch(
            [item[0] for item in ordered],
            [item[0] for item in ordered],
            sequences,
            families=[list(range(index)) for index in range(len(ordered))],
        )
        kept: list[int] = []
        for index, row in enumerate(rows):
            if not any(
                is_similar(row[target], settings.criterion, settings.threshold)
                for target in kept
            ):
                kept.append(index)
        return [ordered[index][2] for index in kept]
    selected: list[tuple[MotifModel, float, T]] = []
    for item in ordered:
        if selected and filter_similar(
            settings.compare(item[0], [kept[0] for kept in selected], sequences),
            settings.criterion,
            settings.threshold,
        ):
            continue
        selected.append(item)
    return [item[2] for item in selected]
