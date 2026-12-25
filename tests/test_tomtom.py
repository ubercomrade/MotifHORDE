from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import replace

import numpy as np
import pytest
from mimosa import (
    PWM,
    adjusted_pvalues,
    reconstruct_pfm,
    BestPerSequence,
    TopFractionHits,
)

from motifhorde.comparison import (
    ComparisonSettings,
    comparison_sequences,
    comparison_value,
)
from motifhorde.io import reconstruct_meme_counts
from motifhorde.external import resolve_command
from motifhorde.tomtom import (
    TomtomResult,
    compare_models,
    read_results,
    tomtom_command,
    tomtom_version,
)

HEADER = "Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\tOrientation\n"
ROW = ["q0", "t0", "0", "0.001", "0.002", "0.9", "4", "+"]


def test_fake_process_preserves_order_and_independent_bh(
    fake_tomtom, pwm_model, tmp_path
):
    command, log = fake_tomtom
    report = tmp_path / "report.jsonl"
    settings = ComparisonSettings(
        "p-value",
        0.05,
        backend="tomtom",
        tomtom_command=str(command),
        tomtom_report=report,
    )
    # Duplicate names cannot collide in Tomtom input/output IDs.
    targets = [replace(pwm_model), replace(pwm_model)]
    rows = settings.compare_batch(
        [pwm_model, pwm_model], targets, comparison_sequences()
    )
    assert rows[0][0].target is targets[0]
    assert rows[1][1].target is targets[1]
    assert rows[0][0].result.q_value == 0.9
    assert comparison_value(rows[0][0], "p-value") == pytest.approx(0.001)
    assert len(log.read_text().splitlines()) == 1
    audit = json.loads(report.read_text())
    assert audit["families"] == [[0, 1], [0, 1]]
    assert audit["results"][0][0]["p_value"] == 0.001
    assert audit["results"][0][0]["adj_p_value"] == 0.001
    assert audit["schema_version"] == 1


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        (0, "foreign", "Unknown"),
        (1, "foreign", "Unknown"),
        (2, "99", "geometry"),
        (2, "0.5", "invalid literal"),
        (3, "nan", "Non-finite"),
        (4, "inf", "Non-finite"),
        (5, "nan", "Non-finite"),
        (3, "-0.1", "significance"),
        (3, "1.1", "significance"),
        (4, "-1", "significance"),
        (5, "1.1", "significance"),
        (6, "0", "geometry"),
        (6, "5", "geometry"),
        (7, "?", "orientation"),
    ],
)
def test_parser_rejects_invalid_rows(tmp_path, column, value, message):
    row = ROW.copy()
    row[column] = value
    path = tmp_path / "tomtom.tsv"
    path.write_text(HEADER + "\t".join(row) + "\n")
    with pytest.raises(ValueError, match=message):
        read_results(path, {"q0": 4}, {"t0": 4})


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("", "header"),
        ("not TSV\n", "header"),
        (HEADER, "Incomplete"),
        (HEADER + "\t".join(ROW) + "\n" + "\t".join(ROW), "Duplicate Tomtom pair"),
        (HEADER + "\t".join(ROW[:-1]), "Malformed"),
        (HEADER + "\t".join([*ROW, "extra"]), "Malformed"),
        (HEADER.rstrip() + "\tQuery_ID\n", "Duplicate Tomtom TSV columns"),
    ],
)
def test_parser_rejects_corrupt_or_incomplete_output(tmp_path, body, message):
    path = tmp_path / "tomtom.tsv"
    path.write_text(body)
    with pytest.raises(ValueError, match=message):
        read_results(path, {"q0": 4}, {"t0": 4})


@pytest.mark.parametrize(
    ("offset", "overlap", "qw", "tw"), [(2, 4, 4, 8), (-2, 4, 8, 4)]
)
def test_parser_accepts_offset_in_either_direction(tmp_path, offset, overlap, qw, tw):
    row = ROW.copy()
    row[2], row[6], row[7] = str(offset), str(overlap), "-"
    path = tmp_path / "tomtom.tsv"
    path.write_text(HEADER + "\t".join(row))
    assert read_results(path, {"q0": qw}, {"t0": tw})["q0", "t0"].orientation == "-"


def test_bh_uses_explicit_family_and_keeps_raw_statistics(monkeypatch, pwm_model):
    import motifhorde.tomtom as adapter

    values = [0.01, 0.04, 0.03, 0.0, 1.0]

    def compare(*args):
        return [[TomtomResult(p, p * 5, 0.99, 0, 4, "+") for p in values]]

    monkeypatch.setattr(adapter, "compare_models", compare)
    settings = ComparisonSettings(
        "p-value", 0.05, backend="tomtom", tomtom_command="fake"
    )
    row = settings.compare_batch(
        [pwm_model], [pwm_model] * 5, comparison_sequences(), families=[[0, 2, 3, 4]]
    )[0]
    assert row[1].result.adj_p_value is None
    np.testing.assert_allclose(
        [row[i].result.adj_p_value for i in [0, 2, 3, 4]], [0.02, 0.04, 0.0, 1.0]
    )
    assert row[2].result.p_value == 0.03
    assert row[2].result.q_value == 0.99
    with pytest.raises(ValueError, match="adjusted p-value"):
        comparison_value(row[1], "p-value")
    empty = settings.compare_batch(
        [pwm_model], [pwm_model] * 5, comparison_sequences(), families=[[]]
    )
    assert all(pair.result.adj_p_value is None for pair in empty[0])
    np.testing.assert_allclose(adjusted_pvalues([0.01, 0.01, 0.9]), [0.015, 0.015, 0.9])


@pytest.mark.parametrize("families", [[], [[-1]], [[2]], [[0, 0]]])
def test_invalid_families_fail_before_running(families, pwm_model):
    settings = ComparisonSettings(
        "p-value", 0.05, backend="tomtom", tomtom_command="missing"
    )
    with pytest.raises(ValueError, match="families"):
        settings.compare_batch(
            [pwm_model], [pwm_model], comparison_sequences(), families=families
        )


def test_empty_batches_do_not_run_external_command(pwm_model):
    settings = ComparisonSettings(
        "p-value", 0.05, backend="tomtom", tomtom_command="missing"
    )
    assert settings.compare_batch([], [pwm_model], comparison_sequences()) == []
    assert settings.compare(pwm_model, [], comparison_sequences()) == []


def test_projection_is_reproducible_and_matches_mimosa(pwm_model):
    seq = comparison_sequences()
    counts, nsites = reconstruct_meme_counts(pwm_model, seq)
    again, n = reconstruct_meme_counts(pwm_model, seq)
    assert nsites == n == 1000
    np.testing.assert_array_equal(counts, again)
    expected = reconstruct_pfm(
        pwm_model, seq, TopFractionHits(0.1, BestPerSequence()), strands="best"
    )
    np.testing.assert_allclose(counts / nsites, expected)


def test_projection_with_no_sites_is_an_error(pwm_model):
    from mimosa import EncodedSequences

    with pytest.raises(ValueError, match="No sites"):
        reconstruct_meme_counts(pwm_model, EncodedSequences.from_strings(["A"]))


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            "print('out'); import sys; print('err',file=sys.stderr); sys.exit(7)",
            "exit code: 7|Return code: 7",
        ),
        ("pass", "did not produce"),
    ],
)
def test_external_process_failures_are_errors(tmp_path, pwm_model, source, message):
    command = tmp_path / "bad-tomtom"
    command.write_text(f"#!{sys.executable}\n{source}\n")
    command.chmod(0o755)
    with pytest.raises((ValueError, RuntimeError), match=message) as exc:
        compare_models([pwm_model], [pwm_model], comparison_sequences(), str(command))
    if "Return code" in str(exc.value):
        assert "out" in str(exc.value) and "err" in str(exc.value)


def test_command_resolution_and_version(fake_tomtom, monkeypatch):
    command, _ = fake_tomtom
    monkeypatch.setenv("HORDEMOTIFS_TOMTOM_COMMAND", str(command))
    assert tomtom_command() == str(command)
    assert tomtom_command("explicit") == "explicit"
    assert tomtom_version(str(command)) == "5.5.9"


def test_version_rejects_garbage(tmp_path):
    command = tmp_path / "not-tomtom"
    command.write_text(f'#!{sys.executable}\nprint("unknown")\n')
    command.chmod(0o755)
    with pytest.raises(ValueError, match="version output"):
        tomtom_version(str(command))


@pytest.mark.external
@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("MOTIFHORDE_RUN_TOMTOM") != "1", reason="opt-in real Tomtom"
)
def test_real_tomtom_identical_and_distinct_models():
    def model(site):
        weights = np.full((5, len(site)), -2.0, dtype=np.float32)
        for i, base in enumerate(site):
            weights["ACGT".index(base), i] = 3.0
        return PWM(site, weights, (0.25,) * 4)

    a, b = model("ACGTTGCA"), model("TTTGGGCCAA")
    settings = ComparisonSettings(
        "p-value", 0.05, backend="tomtom", tomtom_command=tomtom_command()
    )
    rows = settings.compare_batch([a, b], [a, b], comparison_sequences())
    assert rows[0][0].result.adj_p_value < 0.05
    assert rows[1][1].result.adj_p_value < 0.05
    assert rows[0][1].result.adj_p_value > 0.05
    assert rows[1][0].result.adj_p_value > 0.05


@pytest.mark.external
@pytest.mark.integration
@pytest.mark.fullrun
@pytest.mark.skipif(
    os.environ.get("MOTIFHORDE_RUN_TOMTOM") != "1", reason="opt-in real Tomtom"
)
def test_real_streme_tomtom_cli_pipeline(tmp_path):
    from pathlib import Path
    from motifhorde.cli import main_cli

    streme = resolve_command("streme", env_var="HORDEMOTIFS_STREME_COMMAND")
    if not shutil.which(streme):
        pytest.skip("STREME is not installed")
    data = Path(__file__).parent / "test_data/small_pipeline"
    main_cli(
        [
            str(data / "foreground.fa"),
            str(data / "background.fa"),
            str(data / "promoters.fa"),
            str(tmp_path / "output"),
            "--tool",
            "streme",
            "--streme-command",
            streme,
            "--length",
            "4",
            "--nmotifs",
            "1",
            "--comparison-backend",
            "tomtom",
            "--tomtom-command",
            tomtom_command(),
        ]
    )
    root = tmp_path / "output/streme/motifs"
    stats = json.loads((root / "statistics.json").read_text())
    assert stats["comparison"]["backend"] == "tomtom"
    assert len(stats["motifs"]) >= 1
    assert (root / "comparisons.jsonl").is_file()
    assert (tmp_path / "output/streme/screening/statistics.json").is_file()
    assert (tmp_path / "output/streme/splits.json").is_file()
