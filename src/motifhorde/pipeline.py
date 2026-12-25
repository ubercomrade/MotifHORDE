"""Screening, validation, confirmation, refit, and portable output orchestration."""

from __future__ import annotations

import itertools
from importlib.metadata import version
import json
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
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
    comparison_sequences,
    comparison_value,
    default_threshold,
    filter_similar,
    is_similar,
)
from .discovery import MotifDiscoveryTool
from .evaluation import (
    ConfirmationResult,
    DiscoveryTask,
    EvaluatedMotif,
    PerformanceEvaluator,
    VALIDATION_METRICS,
    null_max_threshold,
    run_discovery_tasks,
    select_sequence_rows,
)
from .io import reconstruct_meme_counts, write_fasta, write_meme
from .splitting import DataSplits, SplitSettings, build_splits
from .tomtom import TOMTOM_OPTIONS, tomtom_command as resolve_tomtom, tomtom_version

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class FinalMotif:
    """A validated, refitted model with separate validation and test metrics."""

    model: MotifModel
    name: str
    params: MappingProxyType
    validation_metrics: MappingProxyType
    test_metrics: MappingProxyType | None
    tier: str
    stability: float | None
    fit_source: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))
        object.__setattr__(
            self,
            "validation_metrics",
            MappingProxyType(
                {key: float(value) for key, value in self.validation_metrics.items()}
            ),
        )
        if self.test_metrics is not None:
            object.__setattr__(
                self,
                "test_metrics",
                MappingProxyType(
                    {key: float(value) for key, value in self.test_metrics.items()}
                ),
            )


@dataclass(frozen=True, slots=True)
class _FinalCandidate:
    model: MotifModel
    name: str
    params: MappingProxyType
    validation_metrics: MappingProxyType
    candidate_id: str
    tier: str
    stability: float | None
    fit_source: str


class DeNovoPipeline:
    """Run the MotifHORDE screening and validation workflow."""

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
        split_settings: SplitSettings | None = None,
        split_groups: Mapping[str, str] | None = None,
        signals: Mapping[str, float] | None = None,
        null_shuffles: int = 20,
        validation_metric_threshold: float | None = None,
        validation_alpha: float = 0.05,
        confirmation_top_k: int = 10,
        confirmation_splits: int = 2,
        confirmation_train_fraction: float = 0.7,
        confirmation_min_fraction: float = 1.0,
        include_exploratory: bool = True,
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
        if split_settings is None:
            split_settings = SplitSettings(seed=127 if seed is None else seed)
        elif seed is not None and seed != split_settings.seed:
            raise ValueError("seed conflicts with split_settings.seed")
        if (
            isinstance(null_shuffles, bool)
            or not isinstance(null_shuffles, int)
            or null_shuffles < 1
        ):
            raise ValueError("null_shuffles must be a positive integer")
        if validation_metric_threshold is not None and not np.isfinite(
            validation_metric_threshold
        ):
            raise ValueError("validation_metric_threshold must be finite")
        if (
            isinstance(validation_alpha, bool)
            or not np.isfinite(validation_alpha)
            or not 0 < validation_alpha < 1
        ):
            raise ValueError("validation_alpha must lie strictly between 0 and 1")
        if (
            isinstance(confirmation_top_k, bool)
            or not isinstance(confirmation_top_k, int)
            or confirmation_top_k < 1
        ):
            raise ValueError("confirmation_top_k must be a positive integer")
        if (
            isinstance(confirmation_splits, bool)
            or not isinstance(confirmation_splits, int)
            or confirmation_splits < 1
        ):
            raise ValueError("confirmation_splits must be a positive integer")
        if (
            isinstance(confirmation_train_fraction, bool)
            or not np.isfinite(confirmation_train_fraction)
            or not 0 < confirmation_train_fraction < 1
        ):
            raise ValueError(
                "confirmation_train_fraction must lie strictly between 0 and 1"
            )
        if (
            isinstance(confirmation_min_fraction, bool)
            or not np.isfinite(confirmation_min_fraction)
            or not 0 <= confirmation_min_fraction <= 1
        ):
            raise ValueError("confirmation_min_fraction must lie in [0, 1]")
        if not isinstance(include_exploratory, bool):
            raise ValueError("include_exploratory must be a bool")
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
        self.split_settings = split_settings
        self.seed = split_settings.seed
        self.split_groups = dict(split_groups) if split_groups is not None else None
        self.signals = dict(signals) if signals is not None else None
        self.null_shuffles = null_shuffles
        self.validation_metric_threshold = validation_metric_threshold
        self.validation_alpha = float(validation_alpha)
        self.confirmation_top_k = confirmation_top_k
        self.confirmation_splits = confirmation_splits
        self.confirmation_train_fraction = float(confirmation_train_fraction)
        self.confirmation_min_fraction = float(confirmation_min_fraction)
        self.include_exploratory = include_exploratory
        self.comparison_metadata: dict[str, Any] = {}

    def _metadata(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "backend": self.comparison.backend,
            "criterion": self.comparison.criterion,
            "threshold": self.comparison.threshold,
            "sequence_fingerprint": sequence_fingerprint(comparison_sequences()),
        }
        if self.comparison.backend == "tomtom":
            metadata.update(
                {
                    "contract_version": 1,
                    "command": self.comparison.tomtom_command,
                    "version": tomtom_version(self.comparison.tomtom_command),
                    "options": list(TOMTOM_OPTIONS),
                    "projection": "top-10%-best-per-sequence;strands=best;pseudocount=0.25",
                    "report": "comparisons.jsonl (relative to stage directory)",
                    "correction": "BH via mimosa.adjusted_pvalues; Tomtom q-value is diagnostic",
                    "families": {
                        "nonredundant": "per query over all higher-ranked items before greedy selection",
                        "confirmation": "per shortlist query over all motifs discovered in one confirmation split for its parameter group",
                        "final_assignment": "per refit-model query over all selected target candidates for its parameter group",
                    },
                }
            )
        else:
            metadata.update(
                {
                    "mimosa_version": version("mimosa-tool"),
                    "metric": "jaccard",
                    "min_logerr": 4.0,
                    "search_range": self.comparison.search_range,
                    "normalization": "EmpiricalLogTail",
                    "correction": "per-query BH",
                    "families": {
                        "nonredundant": "per query over already retained targets",
                        "confirmation": "per shortlist query over all motifs discovered in one confirmation split for its parameter group",
                        "final_assignment": "per refit-model query over all selected target candidates for its parameter group",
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
        return metadata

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
        self.comparison_metadata = self._metadata()

        peaks, peak_names = self._read_sequences(foreground_path)
        background, background_names = self._read_sequences(background_path)
        promoters, _ = self._read_sequences(promoters_path)
        foreground_splits = build_splits(
            peak_names,
            peaks,
            self.split_settings,
            signals=self.signals,
            explicit_groups=self.split_groups,
            require_complete_groups=self.split_groups is not None,
        )
        background_settings = replace(self.split_settings, mode=foreground_splits.mode)
        background_splits = build_splits(
            background_names,
            background,
            background_settings,
            explicit_groups=self.split_groups,
            require_complete_groups=False,
        )
        self._validate_background_splits(foreground_splits, background_splits)

        paths = self._prepare_output_dirs(output_dir)
        _write_splits_manifest(
            paths["root"] / "splits.json",
            foreground_splits,
            background_splits,
            peak_names,
            peaks,
            background_names,
            background,
            self.split_settings,
        )
        profile_sequences = comparison_sequences()
        validation_sets = {
            fold.index: (
                select_sequence_rows(peaks, fold.validation),
                select_sequence_rows(
                    background, background_splits.folds[fold.index].validation
                ),
            )
            for fold in foreground_splits.folds
        }
        cache_context = (
            tempfile.TemporaryDirectory(prefix="profile_cache_", dir=paths["root"])
            if self.comparison.backend == "mimosa"
            else nullcontext(None)
        )
        with cache_context as cache_dir:
            base_comparison = replace(
                self.comparison,
                cache=Cache(cache_dir) if cache_dir is not None else None,
                tomtom_report=None,
            )
            candidates, gate_metadata = self._screen(
                foreground_splits,
                background_splits,
                peaks,
                peak_names,
                background,
                background_names,
                validation_sets,
                discovery_params,
                paths["screening"],
                metric,
            )
            self._save_screening(
                candidates,
                gate_metadata,
                paths["screening"],
                foreground_splits,
                metric,
            )
            passed = [candidate for candidate in candidates if candidate.gate_pass]
            screening_comparison = self._stage_comparison(
                base_comparison, paths["screening"]
            )
            deduplicated = _select_nonredundant(
                [
                    (candidate.model, candidate.metrics[metric], candidate)
                    for candidate in passed
                ],
                profile_sequences,
                screening_comparison,
            )
            shortlist = deduplicated[: self.confirmation_top_k]
            confirmation_comparison = self._stage_comparison(
                base_comparison, paths["confirmation"]
            )
            confirmations = self._confirm_shortlist(
                shortlist,
                foreground_splits,
                background_splits,
                peaks,
                peak_names,
                background,
                background_names,
                paths["confirmation"],
                profile_sequences,
                confirmation_comparison,
            )
            final_comparison = self._stage_comparison(base_comparison, paths["motifs"])
            selected = self._select_tiers(deduplicated, confirmations)
            final_candidates = self._refit_and_assign(
                selected,
                foreground_splits,
                background_splits,
                peaks,
                peak_names,
                background,
                background_names,
                paths["root"],
                profile_sequences,
                final_comparison,
                metric,
            )
            kept = _select_nonredundant(
                [
                    (
                        candidate.model,
                        candidate.validation_metrics[metric],
                        candidate,
                    )
                    for candidate in final_candidates
                ],
                profile_sequences,
                final_comparison,
            )
            final_motifs = self._evaluate_test(
                kept,
                foreground_splits,
                background_splits,
                peaks,
                background,
            )
        self._save_results(
            final_motifs,
            paths["motifs"],
            promoters,
            metric,
            foreground_splits,
        )

    @staticmethod
    def _read_sequences(path: str) -> tuple[EncodedSequences, tuple[str, ...]]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"FASTA file not found: {path}")
        return read_fasta(path)

    @staticmethod
    def _validate_background_splits(
        foreground_splits: DataSplits, background_splits: DataSplits
    ) -> None:
        if len(foreground_splits.folds) != len(background_splits.folds):
            raise ValueError("foreground and background split fold counts differ")
        for fold in background_splits.folds:
            if not fold.train or not fold.validation:
                raise ValueError(
                    "background split produced an empty train or validation role"
                )
            if foreground_splits.holdout and not fold.test:
                raise ValueError("background split produced an empty test role")

    def _prepare_output_dirs(self, output_dir: str) -> dict[str, Path]:
        root = Path(output_dir) / self.discovery_tool.name
        result = {
            "root": root,
            "screening": root / "screening",
            "confirmation": root / "confirmation",
            "motifs": root / "motifs",
        }
        conflicts = [
            root / "splits.json",
            root / "bootstrap" / "statistics.json",
            result["screening"] / "statistics.json",
            result["screening"] / "comparisons.jsonl",
            result["confirmation"] / "statistics.json",
            result["confirmation"] / "comparisons.jsonl",
            result["motifs"] / "statistics.json",
            result["motifs"] / "comparisons.jsonl",
            result["motifs"] / "models" / "all_motifs_in_pfm_form.meme",
        ]
        for model_dir in (
            result["screening"] / "models",
            result["confirmation"] / "models",
            result["motifs"] / "models",
        ):
            if model_dir.exists() and any(model_dir.iterdir()):
                conflicts.append(model_dir)
        for task_dir in (
            result["screening"] / "tasks",
            result["confirmation"] / "tasks",
        ):
            if task_dir.exists() and any(task_dir.iterdir()):
                conflicts.append(task_dir)
        if (root / "bootstrap").exists() and any((root / "bootstrap").iterdir()):
            conflicts.append(root / "bootstrap")
        existing = next((path for path in conflicts if path.exists()), None)
        if existing is not None:
            raise FileExistsError(f"MotifHORDE output already exists: {existing}")
        for path in result.values():
            path.mkdir(parents=True, exist_ok=True)
        for path in (
            result["screening"] / "tasks",
            result["screening"] / "models",
            result["confirmation"] / "tasks",
            result["confirmation"] / "models",
            result["motifs"] / "models",
        ):
            path.mkdir(parents=True, exist_ok=True)
        return result

    @staticmethod
    def _stage_comparison(
        base: ComparisonSettings, stage_dir: Path
    ) -> ComparisonSettings:
        if base.backend != "tomtom":
            return base
        return replace(base, tomtom_report=stage_dir / "comparisons.jsonl")

    def _screen(
        self,
        foreground_splits: DataSplits,
        background_splits: DataSplits,
        peaks: EncodedSequences,
        peak_names: Sequence[str],
        background: EncodedSequences,
        background_names: Sequence[str],
        validation_sets: Mapping[int, tuple[EncodedSequences, EncodedSequences]],
        discovery_params: dict[str, Iterable[Any]],
        stage_dir: Path,
        metric: str,
    ) -> tuple[list[EvaluatedMotif], dict[str, Any]]:
        tasks: list[DiscoveryTask] = []
        background_by_fold = {fold.index: fold for fold in background_splits.folds}
        for fold in foreground_splits.folds:
            background_fold = background_by_fold[fold.index]
            train_peaks = select_sequence_rows(peaks, fold.train)
            train_background = select_sequence_rows(background, background_fold.train)
            for params in _iter_param_grid(discovery_params):
                index = len(tasks)
                task_id = f"task_{index:04d}"
                task_dir = stage_dir / "tasks" / task_id
                task_dir.mkdir(parents=True, exist_ok=True)
                fg_path = task_dir / "foreground.fasta"
                bg_path = task_dir / "background.fasta"
                write_fasta(
                    train_peaks,
                    fg_path,
                    [peak_names[i] for i in fold.train],
                )
                write_fasta(
                    train_background,
                    bg_path,
                    [background_names[i] for i in background_fold.train],
                )
                tasks.append(
                    {
                        "task_id": task_id,
                        "index": index,
                        "params": params,
                        "stage": "screening",
                        "fold": fold.index,
                        "fg_path": os.fspath(fg_path),
                        "bg_path": os.fspath(bg_path),
                        "output_dir": os.fspath(task_dir),
                        "number_of_motifs": self.number_of_motifs,
                        "seed": _task_seed(self.split_settings.seed, index),
                    }
                )
        results = run_discovery_tasks(self.discovery_tool, tasks, self.comparison.jobs)
        candidates: list[EvaluatedMotif] = []
        for result in sorted(results, key=lambda item: item["task"]["index"]):
            task = result["task"]
            positives, negatives = validation_sets[task["fold"]]
            for index, model in enumerate(result["motifs"], start=1):
                metrics = self.evaluator.evaluate(
                    model, positives, negatives, self.fpr_threshold
                )
                candidates.append(
                    EvaluatedMotif(
                        model=model,
                        id=f"{task['task_id']}:motif-{index:04d}",
                        task_id=task["task_id"],
                        split="validation",
                        params=task["params"],
                        metrics=metrics,
                        fold=task["fold"],
                    )
                )
        gated, metadata = self._apply_validation_gate(
            candidates, validation_sets, metric
        )
        return gated, metadata

    def _apply_validation_gate(
        self,
        candidates: list[EvaluatedMotif],
        validation_sets: Mapping[int, tuple[EncodedSequences, EncodedSequences]],
        metric: str,
    ) -> tuple[list[EvaluatedMotif], dict[str, Any]]:
        if not candidates:
            return [], {
                "method": "metric_threshold"
                if self.validation_metric_threshold is not None
                else "null_max",
                "threshold": self.validation_metric_threshold,
                "alpha": self.validation_alpha
                if self.validation_metric_threshold is None
                else None,
                "shuffles": self.null_shuffles
                if self.validation_metric_threshold is None
                else None,
                "seed": self.split_settings.seed,
                "thresholds_by_fold": {},
            }
        if self.validation_metric_threshold is not None:
            threshold = float(self.validation_metric_threshold)
            return [
                replace(
                    candidate,
                    gate_pass=bool(candidate.metrics[metric] >= threshold),
                    gate_reason="metric_threshold",
                    gate_threshold=threshold,
                )
                for candidate in candidates
            ], {
                "method": "metric_threshold",
                "threshold": threshold,
                "alpha": None,
                "shuffles": None,
                "seed": self.split_settings.seed,
                "thresholds_by_fold": {},
            }
        by_fold: dict[int, list[EvaluatedMotif]] = {}
        for candidate in candidates:
            by_fold.setdefault(candidate.fold, []).append(candidate)
        thresholds: dict[int, float] = {}
        for fold, group in sorted(by_fold.items()):
            positives, negatives = validation_sets[fold]
            thresholds[fold] = null_max_threshold(
                [candidate.model for candidate in group],
                self.evaluator,
                positives,
                negatives,
                self.fpr_threshold,
                metric,
                shuffles=self.null_shuffles,
                alpha=self.validation_alpha,
                seed=self.split_settings.seed + 1009 * fold,
            )
        return [
            replace(
                candidate,
                gate_pass=bool(candidate.metrics[metric] >= thresholds[candidate.fold]),
                gate_reason="null_max",
                gate_threshold=thresholds[candidate.fold],
            )
            for candidate in candidates
        ], {
            "method": "null_max",
            "threshold": None,
            "alpha": self.validation_alpha,
            "shuffles": self.null_shuffles,
            "seed": self.split_settings.seed,
            "thresholds_by_fold": {
                str(fold): threshold for fold, threshold in sorted(thresholds.items())
            },
        }

    def _save_screening(
        self,
        candidates: list[EvaluatedMotif],
        gate_metadata: dict[str, Any],
        stage_dir: Path,
        splits: DataSplits,
        metric: str,
    ) -> None:
        entries = []
        paths = []
        for candidate in candidates:
            relative = Path("models") / _safe_name(candidate.id)
            target = stage_dir / relative
            _check_new_path(target)
            paths.append(target)
            entries.append(
                {
                    "id": candidate.id,
                    "model": relative.as_posix(),
                    "name": candidate.model.name,
                    "params": dict(candidate.params),
                    "fold": candidate.fold,
                    "validation_metrics": dict(candidate.metrics),
                    "gate_pass": candidate.gate_pass,
                    "gate_reason": candidate.gate_reason,
                    "gate_threshold": candidate.gate_threshold,
                }
            )
        for target, candidate in zip(paths, candidates, strict=True):
            write_model(target, candidate.model)
        _write_statistics(
            stage_dir / "statistics.json",
            self.discovery_tool.name,
            entries,
            self.comparison_metadata,
            stage="screening",
            extra={
                "split": {
                    "mode": splits.mode,
                    "holdout": splits.holdout,
                    "metric": metric,
                },
                "validation_gate": gate_metadata,
            },
        )

    def _confirm_shortlist(
        self,
        shortlist: Sequence[EvaluatedMotif],
        foreground_splits: DataSplits,
        background_splits: DataSplits,
        peaks: EncodedSequences,
        peak_names: Sequence[str],
        background: EncodedSequences,
        background_names: Sequence[str],
        stage_dir: Path,
        profile_sequences: EncodedSequences,
        comparison: ComparisonSettings,
    ) -> dict[str, ConfirmationResult]:
        if not shortlist:
            self._save_confirmation([], {}, stage_dir, foreground_splits)
            return {}
        non_test_foreground = _non_test_indices(foreground_splits, len(peaks))
        non_test_background = _non_test_indices(background_splits, len(background))
        foreground_subset = select_sequence_rows(peaks, non_test_foreground)
        background_subset = select_sequence_rows(background, non_test_background)
        foreground_names = tuple(peak_names[i] for i in non_test_foreground)
        background_names_subset = tuple(
            background_names[i] for i in non_test_background
        )
        signals = (
            {name: self.signals[name] for name in foreground_names}
            if self.signals is not None
            and all(name in self.signals for name in foreground_names)
            else None
        )
        confirmation_settings = SplitSettings(
            mode="cv",
            seed=self.split_settings.seed + 104729,
            min_eval_peaks=1,
            cv_repeats=self.confirmation_splits,
            cv_train_fraction=self.confirmation_train_fraction,
        )
        foreground_folds = build_splits(
            foreground_names,
            foreground_subset,
            confirmation_settings,
            signals=signals,
            explicit_groups=self.split_groups,
            require_complete_groups=bool(self.split_groups),
        )
        background_folds = build_splits(
            background_names_subset,
            background_subset,
            replace(confirmation_settings, seed=confirmation_settings.seed + 7919),
            explicit_groups=self.split_groups,
            require_complete_groups=False,
        )
        if len(foreground_folds.folds) != len(background_folds.folds):
            raise ValueError("confirmation foreground/background fold counts differ")

        grouped_params: dict[tuple[tuple[str, Any], ...], dict[str, Any]] = {}
        for candidate in shortlist:
            grouped_params.setdefault(
                _params_key(candidate.params), dict(candidate.params)
            )
        tasks: list[DiscoveryTask] = []
        for fold in foreground_folds.folds:
            background_fold = background_folds.folds[fold.index]
            train_foreground = select_sequence_rows(foreground_subset, fold.train)
            train_background = select_sequence_rows(
                background_subset, background_fold.train
            )
            for params in grouped_params.values():
                index = len(tasks)
                task_id = f"task_{index:04d}"
                task_dir = stage_dir / "tasks" / task_id
                task_dir.mkdir(parents=True, exist_ok=True)
                fg_path = task_dir / "foreground.fasta"
                bg_path = task_dir / "background.fasta"
                write_fasta(
                    train_foreground,
                    fg_path,
                    [foreground_names[i] for i in fold.train],
                )
                write_fasta(
                    train_background,
                    bg_path,
                    [background_names_subset[i] for i in background_fold.train],
                )
                tasks.append(
                    {
                        "task_id": task_id,
                        "index": index,
                        "params": dict(params),
                        "stage": "confirmation",
                        "fold": fold.index,
                        "fg_path": os.fspath(fg_path),
                        "bg_path": os.fspath(bg_path),
                        "output_dir": os.fspath(task_dir),
                        "number_of_motifs": self.number_of_motifs,
                        "seed": _task_seed(self.split_settings.seed, index),
                    }
                )
        discovered: dict[tuple[int, tuple[tuple[str, Any], ...]], list[MotifModel]] = {}
        if tasks:
            results = run_discovery_tasks(
                self.discovery_tool, tasks, self.comparison.jobs
            )
            for result in sorted(results, key=lambda item: item["task"]["index"]):
                task = result["task"]
                key = (task["fold"], _params_key(task["params"]))
                discovered.setdefault(key, []).extend(result["motifs"])
        fold_count = len(foreground_folds.folds)
        confirmations: dict[str, ConfirmationResult] = {}
        for candidate in shortlist:
            matched = 0
            for fold in foreground_folds.folds:
                models = discovered.get((fold.index, _params_key(candidate.params)), [])
                if not models:
                    continue
                pairs = comparison.compare(candidate, models, profile_sequences)
                if any(
                    is_similar(pair, comparison.criterion, comparison.threshold)
                    for pair in pairs
                ):
                    matched += 1
            confirmations[candidate.id] = ConfirmationResult(
                candidate_id=candidate.id,
                splits_checked=fold_count,
                splits_matched=matched,
                stability=matched / fold_count if fold_count else 0.0,
            )
        self._save_confirmation(shortlist, confirmations, stage_dir, foreground_splits)
        return confirmations

    def _save_confirmation(
        self,
        shortlist: Sequence[EvaluatedMotif],
        confirmations: Mapping[str, ConfirmationResult],
        stage_dir: Path,
        splits: DataSplits,
    ) -> None:
        entries = []
        paths = []
        for rank, candidate in enumerate(shortlist, start=1):
            result = confirmations[candidate.id]
            relative = Path("models") / _safe_name(candidate.id)
            target = stage_dir / relative
            _check_new_path(target)
            paths.append(target)
            entries.append(
                {
                    "id": candidate.id,
                    "candidate_id": candidate.id,
                    "model": relative.as_posix(),
                    "name": candidate.model.name,
                    "params": dict(candidate.params),
                    "shortlist_rank": rank,
                    "stability": result.stability,
                    "splits_checked": result.splits_checked,
                    "splits_matched": result.splits_matched,
                }
            )
        for target, candidate in zip(paths, shortlist, strict=True):
            write_model(target, candidate.model)
        _write_statistics(
            stage_dir / "statistics.json",
            self.discovery_tool.name,
            entries,
            self.comparison_metadata,
            stage="confirmation",
            extra={
                "split": {"mode": splits.mode, "holdout": splits.holdout},
                "confirmation": {
                    "top_k": self.confirmation_top_k,
                    "splits": self.confirmation_splits,
                    "train_fraction": self.confirmation_train_fraction,
                    "min_fraction": self.confirmation_min_fraction,
                },
            },
        )

    def _select_tiers(
        self,
        validated: Sequence[EvaluatedMotif],
        confirmations: Mapping[str, ConfirmationResult],
    ) -> list[EvaluatedMotif]:
        selected: list[EvaluatedMotif] = []
        for candidate in validated:
            confirmation = confirmations.get(candidate.id)
            stability = confirmation.stability if confirmation is not None else None
            confirmed = (
                stability is not None and stability >= self.confirmation_min_fraction
            )
            tier = "confirmed" if confirmed else "exploratory"
            if tier == "exploratory" and not self.include_exploratory:
                continue
            selected.append(replace(candidate, stability=stability, tier=tier))
        return selected

    def _refit_and_assign(
        self,
        selected: Sequence[EvaluatedMotif],
        foreground_splits: DataSplits,
        background_splits: DataSplits,
        peaks: EncodedSequences,
        peak_names: Sequence[str],
        background: EncodedSequences,
        background_names: Sequence[str],
        root: Path,
        profile_sequences: EncodedSequences,
        comparison: ComparisonSettings,
        metric: str,
    ) -> list[_FinalCandidate]:
        if not selected:
            return []
        non_test_foreground = _non_test_indices(foreground_splits, len(peaks))
        non_test_background = _non_test_indices(background_splits, len(background))
        foreground_subset = select_sequence_rows(peaks, non_test_foreground)
        background_subset = select_sequence_rows(background, non_test_background)
        with tempfile.TemporaryDirectory(prefix="refit_", dir=root) as work_dir:
            foreground_path = Path(work_dir) / "foreground.fasta"
            background_path = Path(work_dir) / "background.fasta"
            write_fasta(
                foreground_subset,
                foreground_path,
                [peak_names[i] for i in non_test_foreground],
            )
            write_fasta(
                background_subset,
                background_path,
                [background_names[i] for i in non_test_background],
            )
            groups: dict[tuple[tuple[str, Any], ...], list[EvaluatedMotif]] = {}
            for candidate in selected:
                groups.setdefault(_params_key(candidate.params), []).append(candidate)
            finals: list[_FinalCandidate] = []
            for group_index, group in enumerate(groups.values()):
                params = dict(group[0].params)
                task_dir = Path(work_dir) / f"group_{group_index:04d}"
                task_dir.mkdir(parents=True, exist_ok=True)
                refit_models = self.discovery_tool.discover(
                    os.fspath(foreground_path),
                    os.fspath(background_path),
                    os.fspath(task_dir),
                    number_of_motifs=self.number_of_motifs * 2,
                    **params,
                )
                finals.extend(
                    self._assign_refit_group(
                        group,
                        refit_models,
                        profile_sequences,
                        comparison,
                        metric,
                    )
                )
            return finals

    @staticmethod
    def _assign_refit_group(
        group: Sequence[EvaluatedMotif],
        refit_models: Sequence[MotifModel],
        profile_sequences: EncodedSequences,
        comparison: ComparisonSettings,
        metric: str,
    ) -> list[_FinalCandidate]:
        ordered = list(group)
        rows = (
            comparison.compare_batch(list(refit_models), ordered, profile_sequences)
            if refit_models and ordered
            else []
        )
        assigned: set[int] = set()
        results: list[_FinalCandidate] = []
        for candidate_index, candidate in enumerate(ordered):
            options: list[tuple[float, int]] = []
            for refit_index, row in enumerate(rows):
                if refit_index in assigned:
                    continue
                pair = row[candidate_index]
                if is_similar(pair, comparison.criterion, comparison.threshold):
                    options.append(
                        (
                            comparison_value(pair, comparison.criterion),
                            refit_index,
                        )
                    )
            if options:
                if comparison.criterion == "p-value":
                    _, best_index = min(options, key=lambda item: (item[0], item[1]))
                else:
                    _, best_index = max(options, key=lambda item: (item[0], -item[1]))
                assigned.add(best_index)
                model = refit_models[best_index]
                fit_source = "refit"
            else:
                model = candidate.model
                fit_source = "fallback"
            results.append(
                _FinalCandidate(
                    model=model,
                    name=model.name,
                    params=MappingProxyType(dict(candidate.params)),
                    validation_metrics=MappingProxyType(dict(candidate.metrics)),
                    candidate_id=candidate.id,
                    tier=candidate.tier or "exploratory",
                    stability=candidate.stability,
                    fit_source=fit_source,
                )
            )
        return results

    def _evaluate_test(
        self,
        candidates: Sequence[_FinalCandidate],
        foreground_splits: DataSplits,
        background_splits: DataSplits,
        peaks: EncodedSequences,
        background: EncodedSequences,
    ) -> list[FinalMotif]:
        test_positives = test_negatives = None
        if foreground_splits.holdout:
            fold = foreground_splits.folds[0]
            background_fold = background_splits.folds[0]
            test_positives = select_sequence_rows(peaks, fold.test)
            test_negatives = select_sequence_rows(background, background_fold.test)
        finals: list[FinalMotif] = []
        for candidate in candidates:
            test_metrics = (
                self.evaluator.evaluate(
                    candidate.model,
                    test_positives,
                    test_negatives,
                    self.fpr_threshold,
                )
                if test_positives is not None and test_negatives is not None
                else None
            )
            finals.append(
                FinalMotif(
                    model=candidate.model,
                    name=candidate.name,
                    params=candidate.params,
                    validation_metrics=candidate.validation_metrics,
                    test_metrics=test_metrics,
                    tier=candidate.tier,
                    stability=candidate.stability,
                    fit_source=candidate.fit_source,
                )
            )
        return finals

    def _save_results(
        self,
        records: Sequence[FinalMotif],
        result_dir: Path,
        promoters: EncodedSequences,
        metric: str,
        splits: DataSplits,
    ) -> None:
        ordered = sorted(
            records,
            key=lambda item: item.validation_metrics[metric],
            reverse=True,
        )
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
                    "tier": record.tier,
                    "stability": record.stability,
                    "fit_source": record.fit_source,
                    "validation_metrics": dict(record.validation_metrics),
                    "test_metrics": (
                        dict(record.test_metrics)
                        if record.test_metrics is not None
                        else None
                    ),
                }
            )
        _write_statistics(
            stats_path,
            self.discovery_tool.name,
            entries,
            self.comparison_metadata,
            stage="motifs",
            extra={
                "split": {"mode": splits.mode, "holdout": splits.holdout},
                "metrics_roles": (
                    {"selection": "validation", "final": "test"}
                    if splits.holdout
                    else {
                        "selection": "validation",
                        "final": "validation (CV fallback, no test)",
                    }
                ),
            },
        )


def _write_splits_manifest(
    path: Path,
    foreground_splits: DataSplits,
    background_splits: DataSplits,
    peak_names: Sequence[str],
    peaks: EncodedSequences,
    background_names: Sequence[str],
    background: EncodedSequences,
    settings: SplitSettings,
) -> None:
    _check_new_path(path)

    def serialize(
        splits: DataSplits,
        names: Sequence[str],
        sequences: EncodedSequences,
    ) -> dict[str, Any]:
        folds = []
        for fold in splits.folds:
            roles = {
                "train": {
                    "indices": list(fold.train),
                    "names": [names[i] for i in fold.train],
                },
                "validation": {
                    "indices": list(fold.validation),
                    "names": [names[i] for i in fold.validation],
                },
            }
            if fold.test:
                roles["test"] = {
                    "indices": list(fold.test),
                    "names": [names[i] for i in fold.test],
                }
            folds.append({"fold": fold.index, "roles": roles})
        return {
            "mode": splits.mode,
            "group_source": splits.group_source,
            "sequence_fingerprint": sequence_fingerprint(sequences),
            "folds": folds,
        }

    manifest = {
        "schema_version": 1,
        "requested_mode": settings.mode,
        "mode": foreground_splits.mode,
        "seed": foreground_splits.seed,
        "settings": asdict(settings),
        "foreground": serialize(foreground_splits, peak_names, peaks),
        "background": serialize(background_splits, background_names, background),
    }
    path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _non_test_indices(splits: DataSplits, sequence_count: int) -> list[int]:
    if splits.holdout:
        fold = splits.folds[0]
        return sorted(set(fold.train) | set(fold.validation))
    return list(range(sequence_count))


def _params_key(params: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(params.items()))


def _task_seed(base_seed: int, task_index: int) -> int:
    return base_seed + task_index + 1


def _check_new_path(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {path}")


def _write_statistics(
    path: Path,
    tool: str,
    motifs: list[dict[str, Any]],
    comparison: dict[str, Any],
    *,
    stage: str,
    extra: Mapping[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "schema_version": 2,
        "tool": tool,
        "stage": stage,
        "motifs": motifs,
        "comparison": comparison,
    }
    if extra:
        payload.update(extra)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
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
