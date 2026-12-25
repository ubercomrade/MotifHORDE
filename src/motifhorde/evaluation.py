"""Motif evaluation and reusable discovery task execution."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from types import MappingProxyType
from typing import Any, Iterable, TypedDict

import numpy as np
from mimosa import EncodedSequences, MotifModel, scan

from .discovery import MotifDiscoveryTool

VALIDATION_METRICS = ("auPRC", "auROC", "pauPRC", "pauROC")


@dataclass(frozen=True, slots=True)
class EvaluatedMotif:
    """A discovered model plus task context and validation metrics."""

    model: MotifModel
    id: str
    task_id: str
    split: str
    params: MappingProxyType
    metrics: MappingProxyType
    fold: int = 0
    gate_pass: bool | None = None
    gate_reason: str | None = None
    gate_threshold: float | None = None
    stability: float | None = None
    tier: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))
        object.__setattr__(
            self,
            "metrics",
            MappingProxyType(
                {key: float(value) for key, value in self.metrics.items()}
            ),
        )


@dataclass(frozen=True, slots=True)
class ConfirmationResult:
    """Stability result for one shortlisted validation candidate."""

    candidate_id: str
    splits_checked: int
    splits_matched: int
    stability: float


class DiscoveryTask(TypedDict):
    task_id: str
    index: int
    params: dict[str, Any]
    stage: str
    fold: int
    fg_path: str
    bg_path: str
    output_dir: str
    number_of_motifs: int
    seed: int | None


def select_sequence_rows(
    batch: EncodedSequences, indices: Iterable[int]
) -> EncodedSequences:
    """Select rows without changing their order."""
    return EncodedSequences.from_rows(batch[int(index)] for index in indices)


def _valid_positions(model: MotifModel, sequences: EncodedSequences) -> np.ndarray:
    return scan(model, sequences, strands="best").data


def all_valid_scores(model: MotifModel, sequences: EncodedSequences) -> np.ndarray:
    """Return all finite positional best-strand scores."""
    scores = _valid_positions(model, sequences)
    return scores[np.isfinite(scores)]


def best_scores(model: MotifModel, sequences: EncodedSequences) -> np.ndarray:
    """Return the best finite positional score for every sequence."""
    positions = scan(model, sequences, strands="best")
    values: list[float] = []
    for index in range(len(sequences)):
        row = positions[index]
        if row.size:
            best = float(np.max(row))
            if np.isfinite(best):
                values.append(best)
    return np.asarray(values, dtype=np.float32)


def _roc_curve(labels: np.ndarray, scores: np.ndarray):
    if len(scores) == 0:
        return np.array([0.0]), np.array([0.0]), np.array([np.inf])
    indexes = np.argsort(-scores, kind="stable")
    sorted_scores = scores[indexes]
    sorted_labels = labels[indexes]
    size = np.unique(scores).size + 1
    tpr = np.zeros(size)
    fpr = np.zeros(size)
    thresholds = np.zeros(size)
    thresholds[0] = np.inf
    true_count = false_count = 0
    positives = np.sum(labels == 1)
    negatives = np.sum(labels == 0)
    position = 1
    current_score = sorted_scores[0]
    for index, score in enumerate(sorted_scores):
        if sorted_labels[index] == 1:
            true_count += 1
        else:
            false_count += 1
        if index == len(scores) - 1 or current_score != sorted_scores[index + 1]:
            thresholds[position] = score
            tpr[position] = true_count / positives if positives else 0.0
            fpr[position] = false_count / negatives if negatives else 0.0
            position += 1
            if index < len(scores) - 1:
                current_score = sorted_scores[index + 1]
    return tpr[:position], fpr[:position], thresholds[:position]


def _precision_recall_curve(labels: np.ndarray, scores: np.ndarray):
    if len(scores) == 0:
        return np.array([1.0]), np.array([0.0]), np.array([np.inf])
    indexes = np.argsort(-scores, kind="stable")
    sorted_scores = scores[indexes]
    sorted_labels = labels[indexes]
    size = np.unique(scores).size + 1
    precision = np.zeros(size)
    recall = np.zeros(size)
    thresholds = np.zeros(size)
    precision[0] = 1.0
    thresholds[0] = np.inf
    true_count = false_count = 0
    positives = np.sum(labels == 1)
    negatives = np.sum(labels == 0)
    ratio = 1.0 if negatives == 0 else positives / negatives
    position = 1
    current_score = sorted_scores[0]
    for index, score in enumerate(sorted_scores):
        if sorted_labels[index] == 1:
            true_count += 1
        else:
            false_count += 1
        if index == len(scores) - 1 or current_score != sorted_scores[index + 1]:
            thresholds[position] = score
            denominator = true_count + ratio * false_count
            precision[position] = true_count / denominator if denominator else 1.0
            recall[position] = true_count / positives if positives else 0.0
            position += 1
            if index < len(scores) - 1:
                current_score = sorted_scores[index + 1]
    return precision[:position], recall[:position], thresholds[:position]


def _cut_roc(first, second, thresholds, cutoff):
    if cutoff == -np.inf:
        return first, second, thresholds
    mask = thresholds >= cutoff
    if not np.any(mask):
        return (
            np.array([first[0]], dtype=first.dtype),
            np.array([0.0], dtype=second.dtype),
            np.array([cutoff], dtype=thresholds.dtype),
        )
    last = int(np.where(mask)[0][-1])
    if thresholds[last] == cutoff or last == len(thresholds) - 1:
        return first[: last + 1], second[: last + 1], thresholds[: last + 1]
    s0, s1 = float(thresholds[last]), float(thresholds[last + 1])
    alpha = 0.0 if s0 == s1 else (cutoff - s0) / (s1 - s0)
    first_cut = float(first[last]) + alpha * (
        float(first[last + 1]) - float(first[last])
    )
    second_cut = float(second[last]) + alpha * (
        float(second[last + 1]) - float(second[last])
    )
    return (
        np.concatenate([first[: last + 1], np.array([first_cut], dtype=first.dtype)]),
        np.concatenate(
            [second[: last + 1], np.array([second_cut], dtype=second.dtype)]
        ),
        np.concatenate(
            [thresholds[: last + 1], np.array([cutoff], dtype=thresholds.dtype)]
        ),
    )


def _cut_prc(recall, precision, thresholds, cutoff):
    if cutoff == -np.inf:
        return recall, precision, thresholds
    mask = thresholds >= cutoff
    if not np.any(mask):
        return (
            np.array([0.0], dtype=recall.dtype),
            np.array([precision[0]], dtype=precision.dtype),
            np.array([cutoff], dtype=thresholds.dtype),
        )
    last = int(np.where(mask)[0][-1])
    if thresholds[last] == cutoff or last == len(thresholds) - 1:
        return recall[: last + 1], precision[: last + 1], thresholds[: last + 1]
    s0, s1 = float(thresholds[last]), float(thresholds[last + 1])
    alpha = 0.0 if s0 == s1 else (cutoff - s0) / (s1 - s0)
    recall_cut = float(recall[last]) + alpha * (
        float(recall[last + 1]) - float(recall[last])
    )
    precision_cut = float(precision[last]) + alpha * (
        float(precision[last + 1]) - float(precision[last])
    )
    return (
        np.concatenate(
            [recall[: last + 1], np.array([recall_cut], dtype=recall.dtype)]
        ),
        np.concatenate(
            [precision[: last + 1], np.array([precision_cut], dtype=precision.dtype)]
        ),
        np.concatenate(
            [thresholds[: last + 1], np.array([cutoff], dtype=thresholds.dtype)]
        ),
    )


def _score_cutoff(scores: np.ndarray, tail_probability: float) -> float:
    if scores.size == 0:
        raise ValueError("at least one negative positional score is required")
    if (
        not np.isfinite(tail_probability)
        or tail_probability < 0
        or tail_probability > 1
    ):
        raise ValueError("false-positive threshold must lie in [0, 1]")
    sorted_scores = np.sort(np.asarray(scores, dtype=np.float32))[::-1]
    unique_scores, counts = np.unique(sorted_scores, return_counts=True)
    unique_scores = unique_scores[::-1]
    counts = counts[::-1]
    log_tail = -np.log10(np.cumsum(counts) / scores.size)
    if tail_probability <= 0:
        return float(unique_scores[0])
    mask = log_tail >= -np.log10(tail_probability)
    return (
        float(unique_scores[np.where(mask)[0][-1]])
        if np.any(mask)
        else float(unique_scores[-1])
    )


def _standardized_pauc(raw: float, minimum: float, maximum: float) -> float:
    denominator = maximum - minimum
    return 0.5 if denominator <= 0 else 0.5 * (1.0 + (raw - minimum) / denominator)


class PerformanceEvaluator:
    """Compute ROC, PR, and standardized partial-area metrics."""

    def __init__(self, background_type: str = "sites") -> None:
        if background_type not in {"sites", "peaks"}:
            raise ValueError("background_type must be 'sites' or 'peaks'")
        self.background_type = background_type

    def evaluate(
        self,
        motif: MotifModel,
        positives: EncodedSequences,
        negatives: EncodedSequences,
        err_threshold: float,
    ) -> dict[str, float]:
        if not np.isfinite(err_threshold):
            raise ValueError("false-positive threshold must be finite")
        positive_scores = best_scores(motif, positives)
        negative_scores = (
            all_valid_scores(motif, negatives)
            if self.background_type == "sites"
            else best_scores(motif, negatives)
        )
        if positive_scores.size == 0:
            raise ValueError("motif evaluation requires at least one positive score")
        if negative_scores.size == 0:
            raise ValueError("motif evaluation requires at least one negative score")

        labels = np.concatenate(
            [
                np.ones(positive_scores.size, dtype=np.int8),
                np.zeros(negative_scores.size, dtype=np.int8),
            ]
        )
        scores = np.concatenate([positive_scores, negative_scores]).astype(
            np.float32, copy=False
        )
        precision, recall, pr_thresholds = _precision_recall_curve(labels, scores)
        tpr, fpr, roc_thresholds = _roc_curve(labels, scores)
        cutoff = _score_cutoff(negative_scores, float(err_threshold))
        tpr_cut, fpr_cut, _ = _cut_roc(tpr, fpr, roc_thresholds, cutoff)
        recall_cut, precision_cut, _ = _cut_prc(
            recall, precision, pr_thresholds, cutoff
        )
        fpr_end = float(fpr_cut[-1]) if fpr_cut.size else 0.0
        recall_end = float(recall_cut[-1]) if recall_cut.size else 0.0
        return {
            "auPRC": float(np.trapezoid(precision, recall)),
            "auROC": float(np.trapezoid(tpr, fpr)),
            "pauPRC": _standardized_pauc(
                float(np.trapezoid(precision_cut, recall_cut)),
                0.5 * recall_end,
                recall_end,
            ),
            "pauROC": _standardized_pauc(
                float(np.trapezoid(tpr_cut, fpr_cut)),
                fpr_end * fpr_end / 2.0,
                fpr_end,
            ),
        }


def _task_seed(base_seed: int | None, task_index: int) -> int | None:
    return None if base_seed is None else base_seed + task_index + 1


def _run_discovery_task(
    discovery_tool: MotifDiscoveryTool, task: DiscoveryTask
) -> dict[str, Any]:
    kwargs = dict(task["params"])
    # SITEGA-DISABLED: SiteGA-only per-task seed (the generic seed mechanism arrives in stage 5)
    # if task["seed"] is not None and discovery_tool.name == "sitega":
    #     kwargs["seed"] = task["seed"]
    # SITEGA-DISABLED-END
    try:
        motifs = discovery_tool.discover(
            task["fg_path"],
            task["bg_path"],
            task["output_dir"],
            number_of_motifs=task["number_of_motifs"],
            **kwargs,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Discovery failed for stage={task['stage']} task={task['task_id']} "
            f"fold={task['fold']} params={task['params']}"
        ) from exc
    if not motifs:
        raise RuntimeError(f"Discovery returned no models for task={task['task_id']}")
    return {"task": task, "motifs": motifs}


def run_discovery_tasks(
    discovery_tool: MotifDiscoveryTool, tasks: list[DiscoveryTask], jobs: int
) -> list[dict[str, Any]]:
    """Execute discovery tasks in stable order with bounded process parallelism."""
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if jobs == 1:
        return [_run_discovery_task(discovery_tool, task) for task in tasks]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=context) as executor:
        return list(executor.map(_run_discovery_task, repeat(discovery_tool), tasks))


def shuffle_sequences(sequences: EncodedSequences, seed: int) -> EncodedSequences:
    """Permute bases within every sequence while preserving its composition."""
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(len(sequences)):
        row = np.array(sequences[index], dtype=np.uint8, copy=True)
        if row.size > 1:
            rng.shuffle(row)
        rows.append(row)
    return EncodedSequences.from_rows(rows)


def null_max_threshold(
    models: Iterable[MotifModel],
    evaluator: PerformanceEvaluator,
    positives: EncodedSequences,
    negatives: EncodedSequences,
    err_threshold: float,
    metric: str,
    *,
    shuffles: int,
    alpha: float,
    seed: int,
) -> float:
    """Family-wise threshold from the null-max metric distribution.

    Validation positives are shuffled with the same base-composition per
    sequence for every candidate in the family, so all candidates share the
    same multiplicity correction across the parameter grid.
    """
    model_list = list(models)
    if not model_list:
        return float("inf")
    if shuffles < 1:
        raise ValueError("shuffles must be positive")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    null_maxima: list[float] = []
    for shuffle_index in range(shuffles):
        shuffled = shuffle_sequences(positives, seed + 1_000_003 * shuffle_index)
        null_maxima.append(
            max(
                evaluator.evaluate(model, shuffled, negatives, err_threshold)[metric]
                for model in model_list
            )
        )
    return float(np.quantile(null_maxima, 1.0 - alpha, method="higher"))
