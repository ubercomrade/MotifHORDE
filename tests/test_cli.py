from __future__ import annotations

import pytest

from motifhorde.cli import (
    check_dependencies,
    create_arg_parser,
    main_cli,
    parse_range,
    parse_split_ratios,
    setup_discovery_params,
    setup_discovery_tool,
    validate_args,
)


def _parse(argv: list[str]):
    return create_arg_parser().parse_args(["fg.fa", "bg.fa", "pr.fa", "out", *argv])


def test_cli_keeps_four_positionals():
    parser = create_arg_parser()
    args = parser.parse_args(["foreground.fa", "background.fa", "promoters.fa", "out"])

    assert setup_discovery_params(args) == {"length": [8, 12, 16, 20]}
    help_text = parser.format_help()
    assert "--tomtom-metric" not in help_text
    assert "--pfm-mode" not in help_text
    assert "direct Monte Carlo replicates (default: 500)" in help_text


# SITEGA-DISABLED: SiteGA CLI parameters test
# def test_cli_keeps_four_positionals_and_new_sitega_parameters():
#     parser = create_arg_parser()
#     args = parser.parse_args(
#         [
#             "foreground.fa",
#             "background.fa",
#             "promoters.fa",
#             "out",
#             "-t",
#             "sitega",
#             "--lpd",
#             "4",
#             "--features",
#             "10,20",
#         ]
#     )
#
#     assert setup_discovery_params(args) == {
#         "length": [8, 12, 16, 20],
#         "lpd": [4],
#         "features": [10, 20],
#     }
#     help_text = parser.format_help()
#     assert "--sitega-command" in help_text
# SITEGA-DISABLED-END


# SITEGA-DISABLED: guard tests, invert them when SiteGA is restored
def test_sitega_is_not_available_in_the_cli():
    parser = create_arg_parser()
    positionals = ["fg.fa", "bg.fa", "pr.fa", "out"]

    for extra in (
        ["-t", "sitega"],
        ["--lpd", "4"],
        ["--features", "10,20"],
        ["--sitega-command", "sitega"],
    ):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args([*positionals, *extra])
        assert exc.value.code == 2
    help_text = parser.format_help()
    assert "sitega" not in help_text.lower()
    assert "--lpd" not in help_text
    assert "--features" not in help_text


def test_sitega_is_not_available_in_the_python_api():
    from motifhorde import cli, discovery, external

    assert not hasattr(discovery, "SitegaDiscoveryTool")
    assert not hasattr(discovery, "_read_sitega_manifest")
    assert not hasattr(external, "DEFAULT_SITEGA_COMMAND")
    assert "sitega" not in cli.TOOL_BUILDERS
    assert "sitega" not in cli.TOOL_COMMANDS
    with pytest.raises(ImportError):
        from motifhorde.discovery import SitegaDiscoveryTool  # noqa: F401


# SITEGA-DISABLED-END


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("8", [8]),
        ("8,12,16", [8, 12, 16]),
        ("8-20-4", [8, 12, 16, 20]),
    ],
)
def test_parse_range_accepts_single_list_and_stepped_range(value, expected):
    assert parse_range(value) == expected


@pytest.mark.parametrize("value", ["8-20-0", "10-5-2", "20-8--4"])
def test_parse_range_rejects_zero_step_and_empty_results(value):
    with pytest.raises(ValueError):
        parse_range(value)


def _expect_system_exit(argv: list[str]) -> None:
    parser = create_arg_parser()
    with pytest.raises(SystemExit):
        args = parser.parse_args(["fg.fa", "bg.fa", "pr.fa", "out", *argv])
        validate_args(parser, args)


@pytest.mark.parametrize("jobs", ["0", "-2"])
def test_validate_args_rejects_non_positive_jobs(jobs):
    _expect_system_exit(["--jobs", jobs])


def test_validate_args_rejects_removed_null_distribution():
    _expect_system_exit(["--mimosa-null-distribution", "old"])


# SITEGA-DISABLED: SiteGA --lpd validation test
# def test_validate_args_rejects_out_of_range_lpd_for_sitega():
#     _expect_system_exit(["-t", "sitega", "--lpd", "7"])
# SITEGA-DISABLED-END


@pytest.mark.parametrize(
    "argv",
    [
        ["-t", "streme", "--signal-bed", "peaks.narrowPeak"],
        ["-t", "dimont", "--signal-column", "7"],
        ["-t", "slim", "--signal-bed", "peaks.narrowPeak", "--signal-column", "4"],
    ],
)
def test_validate_args_rejects_misplaced_signal_options(argv):
    _expect_system_exit(argv)


@pytest.mark.parametrize("tool", ["dimont", "slim"])
@pytest.mark.parametrize("length", ["5", "4-12-4", "8,5", "x"])
def test_validate_args_rejects_jstacs_lengths_below_six(tool, length):
    # SlimDimont 2.4.1 crashes below motif width 6 (see
    # SLIMDIMONT_MIN_MOTIF_LENGTH); it trains both the dimont and slim models.
    _expect_system_exit(["-t", tool, "--length", length])


@pytest.mark.parametrize(("tool", "length"), [("slim", "6-18-4"), ("dimont", "6")])
def test_validate_args_accepts_supported_jstacs_lengths(tool, length):
    validate_args(create_arg_parser(), _parse(["-t", tool, "--length", length]))


@pytest.mark.parametrize(
    "argv",
    [
        ["-t", "dimont", "--dimont-order", "-1"],
        ["-t", "dimont", "--dimont-order", "4"],
        ["-t", "slim", "--slim-distance", "0"],
        ["-t", "slim", "--slim-distance", "-5"],
        ["-t", "dimont", "--jstacs-starts", "0"],
        ["-t", "slim", "--jstacs-starts", "101"],
    ],
)
def test_validate_args_rejects_out_of_range_jstacs_options(argv):
    _expect_system_exit(argv)


@pytest.mark.parametrize(
    ("argv", "kind", "motif_order"),
    [
        (["-t", "dimont"], "dimont", 0),
        (["-t", "dimont", "--dimont-order", "3"], "dimont", 3),
        (["-t", "slim"], "slim", -5),
        (["-t", "slim", "--slim-distance", "2"], "slim", -2),
        # The option of the other model has no effect.
        (["-t", "dimont", "--slim-distance", "2"], "dimont", 0),
        (["-t", "slim", "--dimont-order", "3"], "slim", -5),
    ],
)
def test_cli_signs_the_motif_order_from_the_selected_model(argv, kind, motif_order):
    args = _parse(argv)

    validate_args(create_arg_parser(), args)
    tool = setup_discovery_tool(args)

    assert tool.name == kind
    assert tool.motif_order == motif_order


def test_cli_passes_the_shared_jstacs_options_to_both_models():
    for tool in ("dimont", "slim"):
        args = _parse(
            [
                "-t",
                tool,
                "--slimdimont-command",
                "sd",
                "--jstacs-ess",
                "2.5",
                "--jstacs-starts",
                "7",
                "--no-jstacs-modify",
                "--jstacs-bg-order",
                "1",
            ]
        )

        built = setup_discovery_tool(args)

        assert (built.command, built.ess, built.starts, built.modify) == (
            "sd",
            2.5,
            7,
            False,
        )
        assert built.bg_order == 1


@pytest.mark.parametrize("tool", ["dimont", "slim"])
def test_cli_passes_the_signal_table_to_jstacs_tools(tmp_path, tool):
    table = tmp_path / "peaks.narrowPeak"
    table.write_text(
        "1\t1\t100\tpeak_a\t0\t.\t4.5\t0\t0\t10\n"
        "1\t1\t100\tpeak_b\t0\t.\t8.5\t0\t0\t10\n"
    )
    args = _parse(["-t", tool, "--signal-bed", str(table)])

    validate_args(create_arg_parser(), args)

    assert setup_discovery_tool(args).signals == {"peak_a": 4.5, "peak_b": 8.5}
    args = _parse(["-t", tool])
    assert setup_discovery_tool(args).signals is None


def test_validate_args_leaves_comparison_threshold_to_the_pipeline():
    args = _parse([])

    validate_args(create_arg_parser(), args)

    assert args.comparison_threshold is None


def test_check_dependencies_accepts_explicit_commands(tmp_path, monkeypatch):
    for env in (
        "HORDEMOTIFS_STREME_COMMAND",
        "HORDEMOTIFS_MEME_COMMAND",
        "HORDEMOTIFS_MEME2MEME_COMMAND",
        "HORDEMOTIFS_BAMM_COMMAND",
        # SITEGA-DISABLED: "HORDEMOTIFS_SITEGA_COMMAND",
        "HORDEMOTIFS_SLIMDIMONT_COMMAND",
    ):
        monkeypatch.delenv(env, raising=False)
    executable = tmp_path / "fake-tool"
    executable.touch()
    cases = {
        "streme": [
            "--streme-command",
            str(executable),
            "--meme2meme-command",
            str(executable),
        ],
        "meme": [
            "--meme-command",
            str(executable),
            "--meme2meme-command",
            str(executable),
        ],
        "bamm": [
            "--streme-command",
            str(executable),
            "--meme2meme-command",
            str(executable),
            "--bamm-command",
            str(executable),
        ],
        # SITEGA-DISABLED: "sitega": ["--sitega-command", str(executable)],
        "dimont": ["--slimdimont-command", str(executable)],
        "slim": ["--slimdimont-command", str(executable)],
    }
    for tool, extra in cases.items():
        check_dependencies(_parse(["-t", tool, *extra]))


def test_check_dependencies_reports_missing_command():
    args = _parse(["-t", "streme", "--streme-command", "/nonexistent/streme"])

    with pytest.raises(RuntimeError, match="STREME dependency missing"):
        check_dependencies(args)


@pytest.mark.parametrize("tool", ["dimont", "slim"])
def test_check_dependencies_reports_missing_slimdimont(monkeypatch, tool):
    monkeypatch.setenv("HORDEMOTIFS_SLIMDIMONT_COMMAND", "/nonexistent/slimdimont")

    with pytest.raises(RuntimeError, match="SlimDimont dependency missing"):
        check_dependencies(_parse(["-t", tool]))


def test_main_cli_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        main_cli(["--help"])

    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("backend", "criterion"), [("mimosa", "score"), ("tomtom", "p-value")]
)
def test_comparison_backend_defaults(backend, criterion):
    args = _parse(["--comparison-backend", backend])
    validate_args(create_arg_parser(), args)
    assert args.comparison_criterion == criterion


@pytest.mark.parametrize(
    "argv",
    [
        ["--comparison-backend", "tomtom", "--comparison-criterion", "score"],
        ["--comparison-backend", "tomtom", "--mimosa-null-distribution", "null"],
        ["--comparison-backend", "tomtom", "--mimosa-search-range", "10"],
        ["--tomtom-command", "tomtom"],
        ["--comparison-backend", "tomtom", "--comparison-threshold", "1.1"],
        ["--comparison-backend", "tomtom", "--comparison-threshold", "-0.1"],
        ["--comparison-threshold", "nan"],
        ["--mimosa-search-range", "-1"],
    ],
)
def test_comparison_rejects_incompatible_options_early(argv):
    _expect_system_exit(argv)


def test_tomtom_dependency_is_only_required_for_selected_backend(
    fake_tomtom, monkeypatch
):
    command, _ = fake_tomtom
    monkeypatch.setenv("HORDEMOTIFS_STREME_COMMAND", str(command))
    monkeypatch.setenv("HORDEMOTIFS_MEME2MEME_COMMAND", str(command))
    monkeypatch.setenv("HORDEMOTIFS_TOMTOM_COMMAND", "/nonexistent/tomtom")
    check_dependencies(_parse([]))
    with pytest.raises(RuntimeError, match="Tomtom dependency missing"):
        check_dependencies(_parse(["--comparison-backend", "tomtom"]))
    check_dependencies(
        _parse(["--comparison-backend", "tomtom", "--tomtom-command", str(command)])
    )


def test_check_dependencies_requires_meme2meme_for_meme_suite_tools(monkeypatch):
    monkeypatch.setenv("HORDEMOTIFS_STREME_COMMAND", "/bin/true")
    monkeypatch.setenv("HORDEMOTIFS_MEME_COMMAND", "/bin/true")
    monkeypatch.setenv("HORDEMOTIFS_BAMM_COMMAND", "/bin/true")
    monkeypatch.setenv("HORDEMOTIFS_MEME2MEME_COMMAND", "/nonexistent/meme2meme")
    for tool in ("streme", "meme", "bamm"):
        with pytest.raises(RuntimeError, match="meme2meme dependency missing"):
            check_dependencies(_parse(["-t", tool]))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0.6,0.2,0.2", (0.6, 0.2, 0.2)),
        ("60/20/20", (0.6, 0.2, 0.2)),
        ("0.7, 0.15, 0.15", (0.7, 0.15, 0.15)),
    ],
)
def test_parse_split_ratios_accepts_fractions_and_percentages(value, expected):
    assert parse_split_ratios(value) == expected


@pytest.mark.parametrize("value", ["0.6,0.4", "0.6,0.2,0.2,0.1", "a,b,c"])
def test_parse_split_ratios_rejects_malformed_values(value):
    with pytest.raises(ValueError):
        parse_split_ratios(value)


@pytest.mark.parametrize(
    "argv",
    [
        ["--split-ratios", "0.5,0.2,0.2"],
        ["--split-ratios=-0.1,0.5,0.6"],
        ["--seed", "-1"],
        ["--min-eval-peaks", "0"],
        ["--split-mode", "bad"],
        ["--cv-repeats", "0"],
        ["--cv-train-fraction", "1"],
        ["--validation-alpha", "0"],
        ["--validation-alpha", "1"],
        ["--validation-metric-threshold", "nan"],
        ["--null-shuffles", "0"],
        ["--confirmation-top-k", "0"],
        ["--confirmation-splits", "0"],
        ["--confirmation-train-fraction", "0"],
        ["--confirmation-min-fraction", "1.1"],
        ["--split-groups", "/nonexistent/groups.tsv"],
    ],
)
def test_validate_args_rejects_invalid_split_and_validation_settings(argv):
    _expect_system_exit(argv)


def test_validate_args_accepts_new_defaults_and_options(tmp_path):
    groups = tmp_path / "groups.tsv"
    groups.write_text("fg\tg1\nbg\tg2\n")
    args = _parse(
        [
            "--split-ratios",
            "0.7,0.15,0.15",
            "--seed",
            "12",
            "--split-mode",
            "holdout",
            "--min-eval-peaks",
            "5",
            "--validation-metric-threshold",
            "0.5",
            "--validation-alpha",
            "0.01",
            "--null-shuffles",
            "3",
            "--confirmation-top-k",
            "3",
            "--confirmation-splits",
            "3",
            "--confirmation-train-fraction",
            "0.6",
            "--confirmation-min-fraction",
            "0.5",
            "--no-include-exploratory",
            "--split-groups",
            str(groups),
        ]
    )

    validate_args(create_arg_parser(), args)

    assert args.seed == 12
    assert args.split_mode == "holdout"
    assert args.validation_metric_threshold == 0.5
    assert args.null_shuffles == 3
    assert args.confirmation_top_k == 3
    assert args.confirmation_splits == 3
    assert args.confirmation_min_fraction == 0.5
    assert args.include_exploratory is False
    assert args.split_groups == str(groups)


def test_validate_args_rejects_malformed_group_table(tmp_path):
    groups = tmp_path / "groups.tsv"
    groups.write_text("fg\tg1\nfg\tg2\n")
    _expect_system_exit(["--split-groups", str(groups)])


def test_main_cli_runs_full_pipeline_with_fake_streme(tmp_path):
    import json
    import os

    command = tmp_path / "streme-fake"
    meme = (
        "MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n"
        "MOTIF Fake\n"
        "letter-probability matrix: alength= 4 w= 4 nsites= 20 E= 0\n"
        + "0.25 0.25 0.25 0.25\n"
        * 4
    )
    command.write_text(
        f"#!/usr/bin/env python3\nimport sys\nsys.stdout.write({meme!r})\n"
    )
    command.chmod(command.stat().st_mode | 0o111)
    foreground = tmp_path / "foreground.fa"
    background = tmp_path / "background.fa"
    promoters = tmp_path / "promoters.fa"
    for path in (foreground, background, promoters):
        path.write_text(
            ">one\nACGTACGTACGT\n>two\nTACGTACGTACG\n"
            ">three\nGTACGTACGTAC\n>four\nCGTACGTACGTA\n"
        )

    main_cli(
        [
            os.fspath(foreground),
            os.fspath(background),
            os.fspath(promoters),
            os.fspath(tmp_path / "output"),
            "--tool",
            "streme",
            "--streme-command",
            os.fspath(command),
            "--meme2meme-command",
            os.fspath(command),
            "--length",
            "4",
            "--nmotifs",
            "1",
            "--min-eval-peaks",
            "1",
            "--validation-metric-threshold",
            "-1",
            "--comparison-threshold",
            "-1",
            "--confirmation-splits",
            "1",
        ]
    )
    root = tmp_path / "output/streme"
    assert (root / "splits.json").is_file()
    assert (root / "screening/statistics.json").is_file()
    assert (root / "confirmation/statistics.json").is_file()
    stats = json.loads((root / "motifs/statistics.json").read_text())
    assert stats["schema_version"] == 2
    assert len(stats["motifs"]) >= 1
