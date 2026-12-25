from __future__ import annotations

import numpy as np
import pytest
from mimosa import EncodedSequences

from motifhorde.evaluation import (
    EvaluatedMotif,
    PerformanceEvaluator,
    _precision_recall_curve,
    _roc_curve,
    _score_cutoff,
    null_max_threshold,
    run_discovery_tasks,
    shuffle_sequences,
)


def test_run_discovery_tasks_preserves_order_and_seed(tmp_path):
    from motifhorde.discovery import MotifDiscoveryTool

    calls = []

    class RecordingTool(MotifDiscoveryTool):
        def __init__(self):
            super().__init__("fake")

        def discover(
            self, foreground, background, output_dir, number_of_motifs, *args, **kwargs
        ):
            calls.append((foreground, kwargs))
            return [object()]

    tasks = [
        {
            "task_id": f"task_{index:04d}",
            "index": index,
            "params": {"length": 4},
            "stage": "screening",
            "fold": 0,
            "fg_path": f"fg{index}.fa",
            "bg_path": "bg.fa",
            "output_dir": str(tmp_path / str(index)),
            "number_of_motifs": 1,
            "seed": 41 + index,
        }
        for index in range(2)
    ]
    results = run_discovery_tasks(RecordingTool(), tasks, jobs=1)

    assert [result["task"]["index"] for result in results] == [0, 1]
    assert [call[0] for call in calls] == ["fg0.fa", "fg1.fa"]


def test_shuffle_sequences_preserves_composition_and_is_deterministic(sequences):
    first = shuffle_sequences(sequences, 7)
    second = shuffle_sequences(sequences, 7)

    assert first == second
    for original, shuffled in zip(sequences, first, strict=True):
        assert sorted(original.tolist()) == sorted(shuffled.tolist())


def test_null_max_threshold_is_deterministic(pwm_model, sequences):
    from mimosa import EncodedSequences

    evaluator = PerformanceEvaluator("peaks")
    positives = EncodedSequences.from_strings(
        ["ACGTACGTACGT", "TACGTACGTACG", "ACGTACGTACGT", "TACGTACGTACG"]
    )
    first = null_max_threshold(
        [pwm_model],
        evaluator,
        positives,
        sequences,
        0.1,
        "pauROC",
        shuffles=4,
        alpha=0.05,
        seed=11,
    )
    second = null_max_threshold(
        [pwm_model],
        evaluator,
        positives,
        sequences,
        0.1,
        "pauROC",
        shuffles=4,
        alpha=0.05,
        seed=11,
    )

    assert first == second
    assert np.isfinite(first)


def test_evaluator_does_not_mutate_mimosa_model(pwm_model, sequences):
    stats = PerformanceEvaluator("peaks").evaluate(
        pwm_model, sequences, sequences, err_threshold=0.1
    )

    assert set(stats) == {"auPRC", "auROC", "pauPRC", "pauROC"}
    assert not hasattr(pwm_model, "config")
    record = EvaluatedMotif(
        pwm_model,
        "task_0000:motif-0001",
        "task_0000",
        "validation",
        {"length": 4},
        stats,
    )
    assert record.params["length"] == 4
    assert record.metrics["auROC"] == stats["auROC"]


def test_curve_reference_values_include_ties_and_inclusive_cutoff():
    labels = np.array([1, 0, 1, 0], dtype=np.int8)
    scores = np.array([0.9, 0.8, 0.8, 0.1], dtype=np.float32)

    tpr, fpr, thresholds = _roc_curve(labels, scores)
    precision, recall, pr_thresholds = _precision_recall_curve(labels, scores)

    np.testing.assert_allclose(tpr, [0.0, 0.5, 1.0, 1.0])
    np.testing.assert_allclose(fpr, [0.0, 0.0, 0.5, 1.0])
    np.testing.assert_allclose(thresholds, [np.inf, 0.9, 0.8, 0.1])
    np.testing.assert_allclose(precision, [1.0, 1.0, 2 / 3, 0.5])
    np.testing.assert_allclose(recall, [0.0, 0.5, 1.0, 1.0])
    np.testing.assert_allclose(pr_thresholds, [np.inf, 0.9, 0.8, 0.1])
    assert _score_cutoff(scores[labels == 0], 0.5) == float(np.float32(0.8))
    assert np.trapezoid(precision, recall) == pytest.approx(11 / 12)
    assert np.trapezoid(tpr, fpr) == pytest.approx(7 / 8)


def test_evaluator_rejects_missing_valid_class_scores(pwm_model, sequences):
    short = EncodedSequences.from_strings(["AC"])
    evaluator = PerformanceEvaluator("peaks")

    with pytest.raises(ValueError, match="positive score"):
        evaluator.evaluate(pwm_model, short, sequences, err_threshold=0.1)
    with pytest.raises(ValueError, match="negative score"):
        evaluator.evaluate(pwm_model, sequences, short, err_threshold=0.1)
