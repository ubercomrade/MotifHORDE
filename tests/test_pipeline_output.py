from __future__ import annotations

import json
import os
from dataclasses import replace

import numpy as np
import pytest
from mimosa import PWM, EncodedSequences, read_model

from motifhorde.comparison import ComparisonSettings, MatchedPair, comparison_sequences
from motifhorde.discovery import MotifDiscoveryTool
from motifhorde.evaluation import EvaluatedMotif, PerformanceEvaluator
from motifhorde.pipeline import DeNovoPipeline, FinalMotif, _select_nonredundant
from motifhorde.tomtom import TomtomResult


class FakeDiscovery(MotifDiscoveryTool):
    def __init__(self, model):
        super().__init__("fake")
        self.model = model

    def discover(
        self, foreground, background, output_dir, number_of_motifs, *args, **kwargs
    ):
        return [
            replace(self.model, name=f"Fake-{index}")
            for index in range(1, number_of_motifs + 1)
        ]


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
        "odd",
        {},
        {"pauROC": 0.4},
    )
    best = EvaluatedMotif(pwm_model, "best", "task_0001", "odd", {}, {"pauROC": 0.9})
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


def test_pipeline_writes_versioned_bundles_and_refuses_overwrite(tmp_path, pwm_model):
    foreground = tmp_path / "foreground.fa"
    background = tmp_path / "background.fa"
    promoters = tmp_path / "promoters.fa"
    for path in (foreground, background, promoters):
        path.write_text(
            ">one\nACGTACGTACGT\n>two\nTACGTACGTACG\n>three\nACGTACGTACGT\n>four\nTACGTACGTACG\n"
        )
    output = tmp_path / "output"
    pipeline = DeNovoPipeline(
        FakeDiscovery(pwm_model),
        PerformanceEvaluator("peaks"),
        comparison_threshold=-1,
        number_of_motifs=1,
    )

    pipeline.run(
        os.fspath(foreground),
        os.fspath(background),
        os.fspath(promoters),
        os.fspath(output),
        {"length": [4]},
        "pauROC",
    )

    root = output / "fake"
    bootstrap_stats = json.loads((root / "bootstrap" / "statistics.json").read_text())
    final_stats = json.loads((root / "motifs" / "statistics.json").read_text())
    assert bootstrap_stats["schema_version"] == 1
    assert bootstrap_stats["motifs"][0]["split"] == "odd"
    assert final_stats["schema_version"] == 1
    assert list((root / "bootstrap" / "models").iterdir())
    assert not list(root.rglob("*.pkl"))
    assert not list(root.glob("profile_cache_*"))
    for entry in bootstrap_stats["motifs"]:
        assert read_model(root / "bootstrap" / entry["model"]).name == entry["name"]

    with pytest.raises(FileExistsError):
        pipeline.run(
            os.fspath(foreground),
            os.fspath(background),
            os.fspath(promoters),
            os.fspath(output),
            {"length": [4]},
            "pauROC",
        )


def test_pipeline_seed_and_order_are_independent_of_jobs(tmp_path, pwm_model):
    foreground = tmp_path / "foreground.fa"
    background = tmp_path / "background.fa"
    promoters = tmp_path / "promoters.fa"
    for path in (foreground, background, promoters):
        path.write_text(
            ">one\nACGTACGTACGT\n>two\nTACGTACGTACG\n>three\nACGTACGTACGT\n>four\nTACGTACGTACG\n"
        )

    def run(output, jobs):
        DeNovoPipeline(
            FakeDiscovery(pwm_model),
            PerformanceEvaluator("peaks"),
            comparison_threshold=-1,
            number_of_motifs=1,
            jobs=jobs,
            seed=41,
        ).run(
            os.fspath(foreground),
            os.fspath(background),
            os.fspath(promoters),
            os.fspath(output),
            {"length": [4]},
            "pauROC",
        )

    run(tmp_path / "jobs1", 1)
    run(tmp_path / "jobs2", 2)
    for relative in (
        "fake/bootstrap/statistics.json",
        "fake/motifs/statistics.json",
    ):
        first = (tmp_path / "jobs1" / relative).read_bytes()
        second = (tmp_path / "jobs2" / relative).read_bytes()
        assert first == second


def test_pipeline_accepts_mimosa_pvalue_bundle(
    tmp_path, pwm_model, sequences, monkeypatch
):
    monkeypatch.setattr("motifhorde.pipeline.comparison_sequences", lambda: sequences)
    foreground = tmp_path / "foreground.fa"
    background = tmp_path / "background.fa"
    promoters = tmp_path / "promoters.fa"
    fasta = ">one\nACGTACGTACGT\n>two\nTACGTACGTACG\n>three\nACGTACGTACGT\n>four\nTACGTACGTACG\n"
    for path in (foreground, background, promoters):
        path.write_text(fasta)

    DeNovoPipeline(
        FakeDiscovery(pwm_model),
        PerformanceEvaluator("peaks"),
        comparison_criterion="p-value",
        comparison_threshold=1.0,
        mimosa_mc_replicates=2,
        number_of_motifs=1,
    ).run(
        os.fspath(foreground),
        os.fspath(background),
        os.fspath(promoters),
        os.fspath(tmp_path / "output"),
        {"length": [4]},
        "pauROC",
    )

    assert (tmp_path / "output/fake/motifs/statistics.json").is_file()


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


def test_tomtom_bootstrap_compares_full_odd_even_sets(monkeypatch, pwm_model):
    import motifhorde.tomtom as adapter

    calls = []

    def compare(queries, targets, *args):
        calls.append(([q.name for q in queries], [t.name for t in targets]))
        return [
            [
                TomtomResult(
                    0.001 if q.name[0] != t.name[0] else 0.9, 0.1, 0.9, 0, 4, "+"
                )
                for t in targets
            ]
            for q in queries
        ]

    monkeypatch.setattr(adapter, "compare_models", compare)
    records = [
        EvaluatedMotif(
            replace(pwm_model, name=f"{split[0]}{i}"),
            f"{split}{i}",
            f"task{i}",
            split,
            {"length": 4},
            {"pauROC": 0.9 - i * 0.1},
        )
        for split in ("odd", "even")
        for i in range(2)
    ]
    pipeline = DeNovoPipeline(
        FakeDiscovery(pwm_model),
        PerformanceEvaluator("peaks"),
        comparison_backend="tomtom",
    )
    groups = pipeline._compare_bootstrap_motifs(
        records, {"length": [4]}, comparison_sequences(), "pauROC", pipeline.comparison
    )
    assert calls[-1] == (["o0", "o1"], ["e0", "e1"])
    assert [(p.query.id, p.target.id) for p in groups[0]["pairs"]] == [
        ("odd0", "even0"),
        ("odd1", "even1"),
    ]


def test_tomtom_final_assignment_compares_before_assigning_models(
    tmp_path, monkeypatch, pwm_model, sequences
):
    import motifhorde.tomtom as adapter

    calls = []

    def compare(queries, targets, *args):
        calls.append((len(queries), len(targets)))
        values = [[0.001, 0.001, 0.9, 0.9], [0.9, 0.9, 0.001, 0.001]]
        return [[TomtomResult(p, p * 4, 0.9, 0, 4, "+") for p in row] for row in values]

    monkeypatch.setattr(adapter, "compare_models", compare)
    metrics = {key: 0.8 for key in ("auROC", "auPRC", "pauROC", "pauPRC")}
    records = [
        EvaluatedMotif(
            pwm_model,
            str(i),
            str(i),
            "odd" if i % 2 == 0 else "even",
            {"length": 4},
            metrics,
        )
        for i in range(4)
    ]
    pairs = [MatchedPair(records[i], records[i + 1], None) for i in (0, 2)]
    pipeline = DeNovoPipeline(
        FakeDiscovery(pwm_model),
        PerformanceEvaluator("peaks"),
        comparison_backend="tomtom",
        number_of_motifs=1,
    )
    (tmp_path / "fake").mkdir()
    final = pipeline._select_final_motifs(
        [{"params": {"length": 4}, "pairs": pairs}],
        comparison_sequences(),
        sequences,
        "fg",
        "bg",
        str(tmp_path),
        "pauROC",
        pipeline.comparison,
    )
    assert [r.name for r in final] == ["Fake-1", "Fake-2"]
    assert calls == [(2, 4)]


def test_tomtom_full_fake_pipeline_provenance_order_and_no_overwrite(
    tmp_path, pwm_model, fake_tomtom
):
    command, log = fake_tomtom
    fasta = tmp_path / "input.fa"
    fasta.write_text(
        ">one\nACGTACGTACGT\n>two\nTACGTACGTACG\n>three\nACGTACGTACGT\n>four\nTACGTACGTACG\n"
    )

    def run(output, jobs):
        DeNovoPipeline(
            FakeDiscovery(pwm_model),
            PerformanceEvaluator("peaks"),
            comparison_backend="tomtom",
            tomtom_command=str(command),
            number_of_motifs=1,
            jobs=jobs,
            seed=41,
        ).run(
            str(fasta), str(fasta), str(fasta), str(output), {"length": [4]}, "pauROC"
        )

    run(tmp_path / "jobs1", 1)
    run(tmp_path / "jobs2", 2)
    for relative in (
        "bootstrap/statistics.json",
        "motifs/statistics.json",
        "motifs/comparisons.jsonl",
    ):
        assert (tmp_path / "jobs1/fake" / relative).read_bytes() == (
            tmp_path / "jobs2/fake" / relative
        ).read_bytes()
    stats = json.loads((tmp_path / "jobs1/fake/motifs/statistics.json").read_text())
    assert stats["comparison"]["backend"] == "tomtom"
    assert stats["comparison"]["version"] == "5.5.9"
    assert stats["comparison"]["criterion"] == "p-value"
    assert len(stats["motifs"]) == 1
    assert not list((tmp_path / "jobs1").rglob("profile_cache_*"))
    previous = (tmp_path / "jobs1/fake/motifs/comparisons.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        run(tmp_path / "jobs1", 1)
    assert (tmp_path / "jobs1/fake/motifs/comparisons.jsonl").read_bytes() == previous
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
    record = FinalMotif(pwm_model, "Fixture", {}, {"pauROC": 0.8})
    pipeline._save_results(
        [record], tmp_path / "motifs", comparison_sequences(), "pauROC"
    )
    path = tmp_path / "motifs/models/all_motifs_in_pfm_form.meme"
    assert "nsites= 1000" in path.read_text()
    matrix = np.loadtxt(path, skiprows=12)
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0, atol=1e-6)
    assert read_model(path, format="meme").motif_length == pwm_model.motif_length
