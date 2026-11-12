from __future__ import annotations

import logging
import os

import numpy as np
import pytest

from motifhorde.discovery import DimontDiscoveryTool, SlimDiscoveryTool
from motifhorde.io import (
    default_signal_column,
    fill_non_acgt,
    read_peak_signals,
    write_jstacs_background,
    write_jstacs_fasta,
)

NARROW_PEAK = (
    "track name=peaks\n"
    "# a comment\n"
    "1\t100\t200\tpeak_a\t500\t.\t12.5\t30.0\t25.0\t50\n"
    "1\t300\t400\tpeak_b\t900\t.\t3.25\t8.0\t5.0\t40\n"
    "2\t10\t110\tpeak_c\t100\t.\t7\t12.0\t9.0\t60\n"
)


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


def _values(path):
    return [
        line.split("value: ")[1]
        for line in path.read_text().splitlines()
        if line.startswith(">")
    ]


def test_default_column_follows_the_file_type():
    assert default_signal_column("x.narrowPeak") == 7
    assert default_signal_column("x.broadPeak") == 7
    assert default_signal_column("x.bed") == 5
    assert default_signal_column("x") == 5


def test_read_peak_signals_uses_signal_value_of_narrow_peak(tmp_path):
    path = _write(tmp_path, "peaks.narrowPeak", NARROW_PEAK)

    assert read_peak_signals(path) == {"peak_a": 12.5, "peak_b": 3.25, "peak_c": 7.0}
    assert read_peak_signals(path, column=8) == {
        "peak_a": 30.0,
        "peak_b": 8.0,
        "peak_c": 12.0,
    }


def test_read_peak_signals_uses_score_of_plain_bed(tmp_path):
    path = _write(tmp_path, "peaks.bed", NARROW_PEAK)

    assert read_peak_signals(path) == {
        "peak_a": 500.0,
        "peak_b": 900.0,
        "peak_c": 100.0,
    }


@pytest.mark.parametrize(
    ("text", "column", "message"),
    [
        ("1\t1\t2\ta\t5\n1\t3\t4\ta\t6\n", None, "duplicate peak name"),
        ("1\t1\t2\ta\tfive\n", None, "not a number"),
        ("1\t1\t2\ta\tnan\n", None, "not finite"),
        ("1\t1\t2\ta\n", None, "at least 5 columns"),
        ("1\t1\t2\ta\t5\n", 4, "5 or greater"),
        ("# nothing\n", None, "no peak records"),
    ],
)
def test_read_peak_signals_rejects_invalid_tables(tmp_path, text, column, message):
    path = _write(tmp_path, "peaks.bed", text)

    with pytest.raises(ValueError, match=message):
        read_peak_signals(path, column)


def test_signal_decreases_along_the_file_without_a_table(tmp_path):
    source = _write(tmp_path, "fg.fa", ">a\nACGT\n>b\nACGT\n>c\nACGT\n>d\nACGT\n")
    output = tmp_path / "annotated.fa"

    write_jstacs_fasta(os.fspath(source), os.fspath(output))

    assert _values(output) == ["4", "3", "2", "1"]


def test_signal_comes_from_the_table_by_name_or_name_before_separator(tmp_path):
    source = _write(
        tmp_path,
        "fg.fa",
        ">peak_c::2:10-110(*)\nACGT\n>peak_a\nACGT\n>peak_b::1:300-400(+)\nACGT\n",
    )
    output = tmp_path / "annotated.fa"
    signals = read_peak_signals(_write(tmp_path, "p.narrowPeak", NARROW_PEAK))

    write_jstacs_fasta(os.fspath(source), os.fspath(output), signals=signals)

    assert _values(output) == ["7", "12.5", "3.25"]


def test_signal_table_must_cover_every_sequence(tmp_path):
    source = _write(tmp_path, "fg.fa", ">peak_a\nACGT\n>unknown_peak\nACGT\n")

    with pytest.raises(ValueError, match=r"no signal for 1 of 2.*unknown_peak"):
        write_jstacs_fasta(
            os.fspath(source),
            os.fspath(tmp_path / "out.fa"),
            signals={"peak_a": 1.0},
        )


def test_constant_signal_is_rejected_because_jstacs_cannot_use_it(tmp_path):
    source = _write(tmp_path, "fg.fa", ">a\nACGT\n>b\nACGT\n")

    with pytest.raises(ValueError, match="constant"):
        write_jstacs_fasta(
            os.fspath(source),
            os.fspath(tmp_path / "out.fa"),
            signals={"a": 5.0, "b": 5.0},
        )


def _sequences(path):
    return [line for line in path.read_text().splitlines() if not line.startswith(">")]


def test_fill_leaves_a_sequence_without_unknown_symbols_alone():
    row = np.array([0, 1, 2, 3, 0], dtype=np.uint8)

    assert fill_non_acgt(row).tolist() == row.tolist()


def test_fill_replaces_only_the_unknown_positions():
    row = np.array([0, 4, 1, 4, 2, 3, 4], dtype=np.uint8)

    filled = fill_non_acgt(row)

    assert filled.max() <= 3
    keep = row != 4
    assert filled[keep].tolist() == row[keep].tolist()
    assert row.tolist() == [0, 4, 1, 4, 2, 3, 4]  # the input is not modified


def test_fill_draws_with_the_composition_of_the_same_sequence():
    only_a = np.array([0] * 10 + [4] * 50, dtype=np.uint8)
    assert set(fill_non_acgt(only_a).tolist()) == {0}

    row = np.array([0] * 10 + [1] * 30 + [4] * 4000, dtype=np.uint8)
    filled = fill_non_acgt(row)[40:]
    assert set(filled.tolist()) == {0, 1}
    assert abs(float(np.mean(filled == 1)) - 0.75) < 0.05


def test_fill_depends_only_on_the_sequence():
    # The same peak is filled the same way in every bootstrap task and in the
    # final run, whatever its position in the file.
    row = np.array([0, 4, 1, 4, 2, 4, 3, 4, 4, 4] * 20, dtype=np.uint8)

    assert fill_non_acgt(row).tolist() == fill_non_acgt(row.copy()).tolist()


def test_fill_rejects_a_sequence_without_a_nucleotide():
    assert fill_non_acgt(np.array([4, 4, 4], dtype=np.uint8)) is None


def test_jstacs_fasta_has_only_acgt(tmp_path):
    source = _write(tmp_path, "fg.fa", ">a\nACGTNNRYAC\n>b\nTTGACCATGG\n")
    output = tmp_path / "annotated.fa"

    write_jstacs_fasta(os.fspath(source), os.fspath(output))

    rows = _sequences(output)
    assert rows[1] == "TTGACCATGG"
    assert set(rows[0]) <= set("ACGT")
    assert rows[0].startswith("ACGT") and rows[0].endswith("AC")


def test_peaks_without_a_nucleotide_are_excluded_with_a_warning(tmp_path, caplog):
    source = _write(tmp_path, "fg.fa", ">a\nACGT\n>b\nNNNN\n>c\nTTGA\n>d\nnnnn\n")
    output = tmp_path / "annotated.fa"
    signals = {"a": 5.0, "b": 9.0, "c": 3.0, "d": 7.0}

    with caplog.at_level(logging.WARNING, logger="motifhorde.io"):
        write_jstacs_fasta(os.fspath(source), os.fspath(output), signals=signals)

    # The signals of the remaining peaks stay attached to their sequences.
    assert _values(output) == ["5", "3"]
    assert _sequences(output) == ["ACGT", "TTGA"]
    message = "\n".join(record.getMessage() for record in caplog.records)
    assert "2 of 4 peak sequences" in message
    assert "'b'" in message and "'d'" in message


def test_decreasing_signal_stays_strictly_decreasing_after_an_exclusion(tmp_path):
    source = _write(tmp_path, "fg.fa", ">a\nACGT\n>b\nNNNN\n>c\nTTGA\n")
    output = tmp_path / "annotated.fa"

    write_jstacs_fasta(os.fspath(source), os.fspath(output))

    values = [float(value) for value in _values(output)]
    assert values == sorted(values, reverse=True) and len(set(values)) == 2


def test_peaks_must_keep_two_different_signals_after_an_exclusion(tmp_path):
    source = _write(tmp_path, "fg.fa", ">a\nACGT\n>b\nNNNN\n>c\nTTGA\n")

    with pytest.raises(ValueError, match="constant"):
        write_jstacs_fasta(
            os.fspath(source),
            os.fspath(tmp_path / "out.fa"),
            signals={"a": 5.0, "b": 9.0, "c": 5.0},
        )


def test_all_peaks_without_a_nucleotide_is_an_error(tmp_path):
    source = _write(tmp_path, "fg.fa", ">a\nNNNN\n>b\nNNNN\n")

    with pytest.raises(ValueError, match="all peak sequences"):
        write_jstacs_fasta(os.fspath(source), os.fspath(tmp_path / "out.fa"))


def test_background_is_written_as_plain_fasta_with_unknown_symbols_filled(
    tmp_path, caplog
):
    source = _write(tmp_path, "bg.fa", ">x y\nAAAANNAA\n>z\nNNNN\n>w\nCGCG\n")
    output = tmp_path / "train.bg.fa"

    with caplog.at_level(logging.WARNING, logger="motifhorde.io"):
        write_jstacs_background(os.fspath(source), os.fspath(output))

    assert output.read_text().splitlines() == [
        ">background_0",
        "AAAAAAAA",
        ">background_1",
        "CGCG",
    ]
    assert "1 of 3 background sequences" in caplog.text


def test_all_background_sequences_without_a_nucleotide_is_an_error(tmp_path):
    source = _write(tmp_path, "bg.fa", ">x\nNNNN\n")

    with pytest.raises(ValueError, match="all background sequences"):
        write_jstacs_background(os.fspath(source), os.fspath(tmp_path / "out.fa"))


@pytest.mark.parametrize(
    ("tool_cls", "infix"),
    [(DimontDiscoveryTool, "dimont"), (SlimDiscoveryTool, "slim")],
)
def test_jstacs_adapters_write_the_signal_table_into_the_annotated_fasta(
    tmp_path, tool_cls, infix
):
    foreground = _write(tmp_path, "fg.fa", ">peak_a\nACGT\n>peak_b\nACGT\n")
    background = _write(tmp_path, "bg.fa", ">b\nTGCA\n")
    command = tmp_path / f"{infix}-fake"
    # The fake tool only needs to fail after the annotated FASTA was written.
    command.write_text("#!/usr/bin/env python3\nimport sys\nsys.exit(7)\n")
    command.chmod(0o755)
    output = tmp_path / "out"
    tool = tool_cls(
        command=os.fspath(command),
        signals={"peak_a": 1.5, "peak_b": 9.0},
    )

    with pytest.raises(RuntimeError, match="Return code: 7"):
        tool.discover(
            os.fspath(foreground),
            os.fspath(background),
            os.fspath(output),
            1,
            length=6,
        )

    # The annotated FASTA holds the peaks with their table signal; the
    # background is a separate file handed to SlimDimont through bg=.
    assert _values(output / "train.annot.fa") == ["1.5", "9"]
    assert (output / "train.bg.fa").read_text() == ">background_0\nTGCA\n"
