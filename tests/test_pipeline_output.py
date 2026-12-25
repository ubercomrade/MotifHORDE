from __future__ import annotations

import json
import os
from dataclasses import replace

import numpy as np
import pytest
from mimosa import PWM, EncodedSequences, read_fasta, read_model

from motifhorde.comparison import ComparisonSettings, comparison_sequences
from motifhorde.discovery import MotifDiscoveryTool
from motifhorde.evaluation import EvaluatedMotif, PerformanceEvaluator
from motifhorde.pipeline import DeNovoPipeline, FinalMotif, _select_nonredundant
from motifhorde.splitting import DataSplits, SplitFold, SplitSettings
from motifhorde.tomtom import TomtomResult


class FakeDiscovery(MotifDiscoveryTool):
    def __init__(self, model, calls=None):
        super().__init__("fake")
        self.model = model
        self.calls = calls

    def discover(
        self, foreground, background, output_dir, number_of_motifs, *args, **kwargs
    ):
        if self.calls is not None:
            foreground_sequences, foreground_names = read_fasta(foreground)
            background_sequences, background_names = read_fasta(background)
            self.calls.append(
                {
                    "foreground_count": len(foreground_sequences),
                    "foreground_names": tuple(foreground_names),
                    "background_count": len(background_sequences),
                    "background_names": tuple(background_names),
                    "number_of_motifs": number_of_motifs,
                    "params": dict(kwargs),
                }
            )
        return [
            replace(self.model, name=f"Fake-{index}")
            for index in range(1, number_of_motifs + 1)
        ]


def _settings(**overrides):
    values = {"min_eval_peaks": 1, "seed": 41}
    values.update(overrides)
    return SplitSettings(**values)


def _write_small_fasta(tmp_path):
    foreground = tmp_path / "foreground.fa"
    background = tmp_path / "background.fa"
    promoters = tmp_path / "promoters.fa"
    for path in (foreground, background, promoters):
        path.write_text(
            ">one\nACGTACGTACGT\n>two\nTACGTACGTACG\n"
            ">three\nGTACGTACGTAC\n>four\nCGTACGTACGTA\n"
        )
    return foreground, background, promoters


def _run(pipeline, tmp_path, output_name="output", paths=None):
    foreground, background, promoters = paths or _write_small_fasta(tmp_path)
    pipeline.run(
        os.fspath(foreground),
        os.fspath(background),
        os.fspath(promoters),
        os.fspath(tmp_path / output_name),
        {"length": [4]},
        "pauROC",
    )
    return tmp_path / output_name / "fake"


def _sequences_with_rare_sites(site: str) -> tuple[PWM, EncodedSequences]:
    # Mimosa keeps only positions with -log10(ERR) >= 4, and ERR is empirical
    # on the compared sequences: a site must be rarer than 1 in 10,000
    # positions, otherwise no sites remain and every score collapses to zero.
    weights = np.full((5, len(site)), -2.0, dtype=np.float32)
    weights[4] = -3.0
    for position, base in enumerate(site):
        weights["ACGT".index(base), position] = 3.0
    rng = np.random.default_rng(5)
    rows = []
    for index in range(400):
        row = list(rng.choice(list("ACGT"), 200))
        if index < 4:
            start = int(rng.integers(0, 200 - len(site)))
            row[start : start + len(site)] = site
        rows.append("".join(row))
    return PWM("Strong", weights, (0.25,) * 4), EncodedSequences.from_strings(rows)


def test_select_nonredundant_keeps_best_of_similar_motifs():
    pwm_model, long_sequences = _sequences_with_rare_sites("ACGTTGCA")
    worse = EvaluatedMotif(
        replace(pwm_model, name="Similar"),
        "worse",
        "task_0000",
        "validation",
        {},
        {"pauROC": 0.4},
    )
    best = EvaluatedMotif(
        pwm_model, "best", "task_0001", "validation", {}, {"pauROC": 0.9}
    )
    settings = ComparisonSettings(criterion="score", threshold=0.9)

    kept = _select_nonredundant(
        [
            (worse.model, worse.metrics["pauROC"], worse),
            (best.model, best.metrics["pauROC"], best),
        ],
        long_sequences,
        settings,
    )

    assert [record.id for record in kept] == ["best"]


def test_pipeline_fills_default_comparison_threshold():
    pipeline = DeNovoPipeline(FakeDiscovery(None), PerformanceEvaluator("peaks"))

    assert pipeline.comparison.threshold == pytest.approx(0.9)


def test_pipeline_defaults_to_500_mc_replicates():
    pipeline = DeNovoPipeline(
        FakeDiscovery(None),
        PerformanceEvaluator("peaks"),
        comparison_criterion="p-value",
    )
    assert pipeline.comparison.mc_replicates == 500
    assert ComparisonSettings(criterion="p-value", threshold=0.05).mc_replicates == 500
    assert (
        DeNovoPipeline(
            FakeDiscovery(None),
            PerformanceEvaluator("peaks"),
            comparison_criterion="p-value",
            mimosa_mc_replicates=1000,
        ).comparison.mc_replicates
        == 1000
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mimosa_mc_replicates": 0},
        {"mimosa_mc_seed": -1},
        {"comparison_criterion": "score", "mimosa_mc_seed": 1},
    ],
)
def test_pipeline_rejects_invalid_mc_options(kwargs):
    with pytest.raises(ValueError):
        DeNovoPipeline(FakeDiscovery(None), PerformanceEvaluator("peaks"), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"null_shuffles": 0},
        {"validation_alpha": 0.0},
        {"validation_alpha": 1.0},
        {"confirmation_top_k": 0},
        {"confirmation_splits": 0},
        {"confirmation_train_fraction": 1.0},
        {"confirmation_min_fraction": 1.1},
        {"include_exploratory": "yes"},
    ],
)
def test_pipeline_rejects_invalid_validation_settings(kwargs):
    with pytest.raises(ValueError):
        DeNovoPipeline(FakeDiscovery(None), PerformanceEvaluator("peaks"), **kwargs)


def test_pipeline_rejects_conflicting_seed_and_split_settings():
    with pytest.raises(ValueError, match="seed conflicts"):
        DeNovoPipeline(
            FakeDiscovery(None),
            PerformanceEvaluator("peaks"),
            seed=1,
            split_settings=_settings(seed=2),
        )


def test_pipeline_writes_versioned_bundles_and_refuses_overwrite(tmp_path, pwm_model):
    pipeline = DeNovoPipeline(
        FakeDiscovery(pwm_model),
        PerformanceEvaluator("peaks"),
        comparison_threshold=-1,
        validation_metric_threshold=-1,
        number_of_motifs=1,
        split_settings=_settings(),
    )
    root = _run(pipeline, tmp_path)

    splits = json.loads((root / "splits.json").read_text())
    assert splits["mode"] == "holdout"
    assert splits["foreground"]["group_source"] == "sequences"
    assert set(splits["foreground"]["folds"][0]["roles"]) == {
        "train",
        "validation",
        "test",
    }
    screening = json.loads((root / "screening" / "statistics.json").read_text())
    confirmation = json.loads((root / "confirmation" / "statistics.json").read_text())
    final = json.loads((root / "motifs" / "statistics.json").read_text())
    assert screening["schema_version"] == 2
    assert screening["stage"] == "screening"
    assert screening["split"]["holdout"] is True
    assert 0 <= screening["motifs"][0]["validation_metrics"]["pauROC"] <= 1
    assert screening["motifs"][0]["gate_pass"] is True
    assert screening["validation_gate"]["method"] == "metric_threshold"
    assert confirmation["schema_version"] == 2
    assert confirmation["stage"] == "confirmation"
    assert confirmation["motifs"][0]["stability"] == 1.0
    assert final["schema_version"] == 2
    assert final["stage"] == "motifs"
    assert final["motifs"][0]["tier"] == "confirmed"
    assert final["motifs"][0]["fit_source"] == "refit"
    assert final["motifs"][0]["validation_metrics"]["pauROC"] >= 0
    assert final["motifs"][0]["test_metrics"]["pauROC"] >= 0
    assert list((root / "screening" / "models").iterdir())
    assert list((root / "confirmation" / "models").iterdir())
    assert list((root / "motifs" / "models").iterdir())
    assert not list(tmp_path.rglob("*.pkl"))
    assert not list(tmp_path.rglob("profile_cache_*"))
    for entry in screening["motifs"]:
        assert read_model(root / "screening" / entry["model"]).name == entry["name"]
    for entry in final["motifs"]:
        assert read_model(root / "motifs" / entry["model"]).name == entry["name"]

    with pytest.raises(FileExistsError):
        _run(pipeline, tmp_path)


def test_pipeline_seed_and_order_are_independent_of_jobs(tmp_path, pwm_model):
    paths = _write_small_fasta(tmp_path)

    def run(output, jobs):
        pipeline = DeNovoPipeline(
            FakeDiscovery(pwm_model),
            PerformanceEvaluator("peaks"),
            comparison_threshold=-1,
            validation_metric_threshold=-1,
            number_of_motifs=1,
            jobs=jobs,
            split_settings=_settings(),
        )
        return _run(pipeline, tmp_path, output_name=output, paths=paths)

    first_root = run("jobs1", 1)
    second_root = run("jobs2", 2)
    for relative in (
        "splits.json",
        "screening/statistics.json",
        "confirmation/statistics.json",
        "motifs/statistics.json",
    ):
        assert (first_root / relative).read_bytes() == (
            second_root / relative
        ).read_bytes()


def test_pipeline_accepts_mimosa_pvalue_bundle(
    tmp_path, pwm_model, sequences, monkeypatch
):
    monkeypatch.setattr("motifhorde.pipeline.comparison_sequences", lambda: sequences)
    pipeline = DeNovoPipeline(
        FakeDiscovery(pwm_model),
        PerformanceEvaluator("peaks"),
        comparison_criterion="p-value",
        comparison_threshold=1.0,
        mimosa_mc_replicates=2,
        number_of_motifs=1,
        validation_metric_threshold=-1,
        split_settings=_settings(),
    )
    root = _run(pipeline, tmp_path)

    assert (root / "motifs" / "statistics.json").is_file()


def test_pipeline_screening_uses_train_and_excludes_test_from_confirmation_and_refit(
    tmp_path, pwm_model
):
    calls = []
    pipeline = DeNovoPipeline(
        FakeDiscovery(pwm_model, calls),
        PerformanceEvaluator("peaks"),
        comparison_threshold=-1,
        validation_metric_threshold=-1,
        number_of_motifs=1,
        split_settings=_settings(),
        confirmation_splits=1,
    )
    root = _run(pipeline, tmp_path)
    splits = json.loads((root / "splits.json").read_text())
    roles = splits["foreground"]["folds"][0]["roles"]
    test_names = set(roles["test"]["names"])
    train_names = set(roles["train"]["names"])

    screening_calls = [call for call in calls if call["number_of_motifs"] == 1]
    assert screening_calls
    assert set(screening_calls[0]["foreground_names"]) == train_names
    assert not (set(screening_calls[0]["foreground_names"]) & test_names)
    for call in calls:
        assert not (set(call["foreground_names"]) & test_names)
    refit_calls = [call for call in calls if call["number_of_motifs"] == 2]
    assert len(refit_calls) == 1
    assert set(refit_calls[0]["foreground_names"]) == set(
        roles["train"]["names"]
    ) | set(roles["validation"]["names"])


def test_pipeline_validation_gate_can_reject_all_candidates(tmp_path, pwm_model):
    pipeline = DeNovoPipeline(
        FakeDiscovery(pwm_model),
        PerformanceEvaluator("peaks"),
        comparison_threshold=-1,
        validation_metric_threshold=1.1,
        number_of_motifs=1,
        split_settings=_settings(),
    )
    root = _run(pipeline, tmp_path)

    screening = json.loads((root / "screening" / "statistics.json").read_text())
    final = json.loads((root / "motifs" / "statistics.json").read_text())
    assert screening["motifs"][0]["gate_pass"] is False
    assert screening["motifs"][0]["gate_reason"] == "metric_threshold"
    assert final["motifs"] == []


def test_pipeline_null_gate_metadata_is_recorded(tmp_path, pwm_model):
    pipeline = DeNovoPipeline(
        FakeDiscovery(pwm_model),
        PerformanceEvaluator("peaks"),
        comparison_threshold=-1,
        null_shuffles=2,
        validation_alpha=0.05,
        number_of_motifs=1,
        split_settings=_settings(),
    )
    root = _run(pipeline, tmp_path)

    screening = json.loads((root / "screening" / "statistics.json").read_text())
    assert screening["validation_gate"]["method"] == "null_max"
    assert screening["validation_gate"]["shuffles"] == 2
    assert screening["validation_gate"]["alpha"] == 0.05
    assert screening["motifs"][0]["gate_reason"] == "null_max"
    assert isinstance(screening["motifs"][0]["gate_threshold"], float)


def test_pipeline_exploratory_tier_and_fallback_assignment(tmp_path, pwm_model):
    pipeline = DeNovoPipeline(
        FakeDiscovery(pwm_model),
        PerformanceEvaluator("peaks"),
        comparison_threshold=1.1,
        validation_metric_threshold=-1,
        number_of_motifs=1,
        split_settings=_settings(),
    )
    root = _run(pipeline, tmp_path)

    confirmation = json.loads((root / "confirmation" / "statistics.json").read_text())
    final = json.loads((root / "motifs" / "statistics.json").read_text())
    assert confirmation["motifs"][0]["stability"] == 0.0
    assert final["motifs"][0]["tier"] == "exploratory"
    assert final["motifs"][0]["fit_source"] == "fallback"

    hidden_root = _run(
        DeNovoPipeline(
            FakeDiscovery(pwm_model),
            PerformanceEvaluator("peaks"),
            comparison_threshold=1.1,
            validation_metric_threshold=-1,
            number_of_motifs=1,
            split_settings=_settings(),
            include_exploratory=False,
        ),
        tmp_path,
        output_name="no_exploratory",
    )
    assert (
        json.loads((hidden_root / "motifs" / "statistics.json").read_text())["motifs"]
        == []
    )


def test_pipeline_small_batch_falls_back_to_cv_without_test(tmp_path, pwm_model):
    pipeline = DeNovoPipeline(
        FakeDiscovery(pwm_model),
        PerformanceEvaluator("peaks"),
        comparison_threshold=-1,
        validation_metric_threshold=-1,
        number_of_motifs=1,
        split_settings=SplitSettings(min_eval_peaks=100, seed=41),
        confirmation_splits=1,
    )
    root = _run(pipeline, tmp_path)

    splits = json.loads((root / "splits.json").read_text())
    assert splits["mode"] == "cv"
    assert splits["requested_mode"] == "auto"
    assert "test" not in splits["foreground"]["folds"][0]["roles"]
    screening = json.loads((root / "screening" / "statistics.json").read_text())
    final = json.loads((root / "motifs" / "statistics.json").read_text())
    assert screening["split"]["mode"] == "cv"
    assert screening["split"]["holdout"] is False
    assert final["split"]["holdout"] is False
    assert final["motifs"][0]["test_metrics"] is None


def test_pipeline_uses_validation_metrics_for_ranking_and_test_once(
    tmp_path, pwm_model
):
    class RecordingEvaluator(PerformanceEvaluator):
        def __init__(self):
            super().__init__("peaks")
            self.calls = []

        def evaluate(self, motif, positives, negatives, err_threshold):
            self.calls.append((len(positives), len(negatives)))
            return super().evaluate(motif, positives, negatives, err_threshold)

    evaluator = RecordingEvaluator()
    pipeline = DeNovoPipeline(
        FakeDiscovery(pwm_model),
        evaluator,
        comparison_threshold=-1,
        validation_metric_threshold=-1,
        number_of_motifs=1,
        split_settings=_settings(),
    )
    _run(pipeline, tmp_path)
    # One screening validation pass and one final test pass for one candidate.
    assert len(evaluator.calls) == 2


def test_pipeline_reports_missing_split_groups_before_output(tmp_path, pwm_model):
    foreground, background, promoters = _write_small_fasta(tmp_path)
    pipeline = DeNovoPipeline(
        FakeDiscovery(pwm_model),
        PerformanceEvaluator("peaks"),
        comparison_threshold=-1,
        validation_metric_threshold=-1,
        number_of_motifs=1,
        split_settings=_settings(),
        split_groups={"one": "g1"},
    )
    with pytest.raises(ValueError, match="--split-groups has no group"):
        pipeline.run(
            os.fspath(foreground),
            os.fspath(background),
            os.fspath(promoters),
            os.fspath(tmp_path / "output"),
            {"length": [4]},
            "pauROC",
        )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"comparison_criterion": "score"},
        {"mimosa_mc_seed": 1},
        {"mimosa_search_range": 10},
        {"comparison_threshold": 1.1},
    ],
)
def test_tomtom_api_rejects_incompatible_settings(kwargs):
    with pytest.raises(ValueError):
        DeNovoPipeline(
            FakeDiscovery(None),
            PerformanceEvaluator("peaks"),
            comparison_backend="tomtom",
            **kwargs,
        )


def test_tomtom_nonredundancy_families_do_not_depend_on_greedy_decisions(
    monkeypatch, pwm_model
):
    import motifhorde.tomtom as adapter

    models = [replace(pwm_model, name=name) for name in ("A", "B", "C")]
    calls = []

    def compare(queries, targets, *args):
        calls.append(([q.name for q in queries], [t.name for t in targets]))
        values = [[0, 0.9, 0.9], [0.001, 0, 0.9], [0.04, 0.8, 0]]
        return [[TomtomResult(p, p * 3, p, 0, 4, "+") for p in row] for row in values]

    monkeypatch.setattr(adapter, "compare_models", compare)
    settings = ComparisonSettings(
        "p-value", 0.05, backend="tomtom", tomtom_command="fake"
    )
    kept = _select_nonredundant(
        [(m, 1 - i * 0.1, m.name) for i, m in enumerate(models)],
        comparison_sequences(),
        settings,
    )
    # B is removed, but remains in C's family: C->A adjusted p=.08, not .04.
    assert kept == ["A", "C"]
    assert calls == [(["A", "B", "C"], ["A", "B", "C"])]


def test_tomtom_final_assignment_compares_before_assigning_models(
    monkeypatch, pwm_model, sequences
):
    import motifhorde.tomtom as adapter

    calls = []

    def compare(queries, targets, *args):
        calls.append((len(queries), len(targets)))
        values = [[0.001, 0.9], [0.9, 0.001]]
        return [[TomtomResult(p, p * 4, 0.9, 0, 4, "+") for p in row] for row in values]

    monkeypatch.setattr(adapter, "compare_models", compare)
    metrics = {key: 0.8 for key in ("auROC", "auPRC", "pauROC", "pauPRC")}
    candidates = [
        EvaluatedMotif(
            replace(pwm_model, name=f"c{i}"),
            f"c{i}",
            f"t{i}",
            "validation",
            {"length": 4},
            metrics,
            tier="confirmed",
        )
        for i in range(2)
    ]
    refit_models = [replace(pwm_model, name="r0"), replace(pwm_model, name="r1")]
    settings = ComparisonSettings(
        "p-value", 0.05, backend="tomtom", tomtom_command="fake"
    )
    final = DeNovoPipeline._assign_refit_group(
        candidates, refit_models, comparison_sequences(), settings, "pauROC"
    )
    assert [record.name for record in final] == ["r0", "r1"]
    assert [record.fit_source for record in final] == ["refit", "refit"]
    assert calls == [(2, 2)]


def test_tomtom_full_fake_pipeline_provenance_order_and_no_overwrite(
    tmp_path, pwm_model, fake_tomtom
):
    command, log = fake_tomtom
    foreground, background, promoters = _write_small_fasta(tmp_path)

    def run(output, jobs):
        pipeline = DeNovoPipeline(
            FakeDiscovery(pwm_model),
            PerformanceEvaluator("peaks"),
            comparison_backend="tomtom",
            tomtom_command=str(command),
            number_of_motifs=1,
            jobs=jobs,
            split_settings=_settings(),
            validation_metric_threshold=-1,
            confirmation_splits=1,
        )
        return _run(
            pipeline,
            tmp_path,
            output_name=output,
            paths=(foreground, background, promoters),
        )

    first_root = run("jobs1", 1)
    second_root = run("jobs2", 2)
    for relative in (
        "splits.json",
        "screening/statistics.json",
        "confirmation/statistics.json",
        "motifs/statistics.json",
        "screening/comparisons.jsonl",
        "confirmation/comparisons.jsonl",
        "motifs/comparisons.jsonl",
    ):
        assert (first_root / relative).read_bytes() == (
            second_root / relative
        ).read_bytes()
    stats = json.loads((first_root / "motifs" / "statistics.json").read_text())
    assert stats["comparison"]["backend"] == "tomtom"
    assert stats["comparison"]["version"] == "5.5.9"
    assert stats["comparison"]["criterion"] == "p-value"
    assert len(stats["motifs"]) == 1
    assert not list((first_root.parent).rglob("profile_cache_*"))
    previous = (first_root / "motifs" / "comparisons.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        run("jobs1", 1)
    assert (first_root / "motifs" / "comparisons.jsonl").read_bytes() == previous
    assert len(log.read_text().splitlines()) > 2


def test_tomtom_is_checked_before_discovery_or_outputs(tmp_path, pwm_model):
    pipeline = DeNovoPipeline(
        FakeDiscovery(pwm_model),
        PerformanceEvaluator("peaks"),
        comparison_backend="tomtom",
        tomtom_command="/nonexistent/tomtom",
    )
    with pytest.raises(RuntimeError, match="failed to start"):
        pipeline.run("fg", "bg", "pr", str(tmp_path / "out"), {"length": [4]}, "pauROC")
    assert not (tmp_path / "out").exists()


def test_final_meme_export_retains_site_count_and_probabilities(tmp_path, pwm_model):
    pipeline = DeNovoPipeline(FakeDiscovery(pwm_model), PerformanceEvaluator("peaks"))
    record = FinalMotif(
        pwm_model,
        "Fixture",
        {},
        {"pauROC": 0.8},
        {"pauROC": 0.7},
        "confirmed",
        1.0,
        "refit",
    )
    pipeline._save_results(
        [record],
        tmp_path / "motifs",
        comparison_sequences(),
        "pauROC",
        DataSplits("holdout", (SplitFold(0, (0,), (1,), (2,)),), 41, "sequences"),
    )
    path = tmp_path / "motifs/models/all_motifs_in_pfm_form.meme"
    assert "nsites= 1000" in path.read_text()
    matrix = np.loadtxt(path, skiprows=12)
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0, atol=1e-6)
    assert read_model(path, format="meme").motif_length == pwm_model.motif_length
