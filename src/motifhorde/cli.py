"""Command-line interface for MotifHORDE."""

from __future__ import annotations

import argparse
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

from .discovery import (
    DIMONT_MAX_ORDER,
    MAX_JSTACS_STARTS,
    SLIMDIMONT_MIN_MOTIF_LENGTH,
    BammDiscoveryTool,
    DimontDiscoveryTool,
    MemeDiscoveryTool,
    MotifDiscoveryTool,
    # SITEGA-DISABLED: SitegaDiscoveryTool,
    SlimDiscoveryTool,
    StremeDiscoveryTool,
)
from .evaluation import PerformanceEvaluator
from .external import (
    DEFAULT_BAMM_COMMAND,
    DEFAULT_MEME2MEME_COMMAND,
    DEFAULT_MEME_COMMAND,
    # SITEGA-DISABLED: DEFAULT_SITEGA_COMMAND,
    DEFAULT_SLIMDIMONT_COMMAND,
    DEFAULT_STREME_COMMAND,
    resolve_command,
)
from .io import read_peak_signals
from .pipeline import DeNovoPipeline
from .splitting import SplitSettings, read_group_table


def parse_range(value: str) -> list[int]:
    if "," in value:
        result = [int(item.strip()) for item in value.split(",")]
    elif value.count("-") == 2:
        start, end, step = (int(item) for item in value.split("-"))
        if step == 0:
            raise ValueError("range step must not be zero")
        result = list(range(start, end + (1 if step > 0 else -1), step))
    else:
        result = [int(value)]
    if not result:
        raise ValueError(f"empty range: {value}")
    return result


def parse_split_ratios(value: str) -> tuple[float, float, float]:
    parts = re.split(r"[,/]", value.strip())
    if len(parts) != 3:
        raise ValueError("split ratios must contain three values")
    try:
        values = [float(part) for part in parts]
    except ValueError:
        raise ValueError("split ratios must be numbers") from None
    if all(number > 1 for number in values) and abs(sum(values) - 100) < 1e-6:
        values = [number / 100.0 for number in values]
    return values[0], values[1], values[2]


def create_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MotifHORDE de novo motif discovery with train/validation/test validation"
    )
    parser.add_argument("foreground")
    parser.add_argument("background")
    parser.add_argument("promoters")
    parser.add_argument("output")

    discovery = parser.add_argument_group("discovery")
    discovery.add_argument(
        "-t",
        "--tool",
        choices=["streme", "meme", "bamm", "dimont", "slim"],
        default="streme",
    )
    discovery.add_argument("-n", "--nmotifs", type=int, default=5)
    discovery.add_argument("-l", "--length", default="8-20-4")
    discovery.add_argument("-o", "--order", default="1-4-1")
    # SITEGA-DISABLED: SiteGA --lpd and --features options
    # discovery.add_argument(
    #     "--lpd",
    #     type=int,
    #     default=6,
    #     help="SiteGA maximum LPD distance (1..6)",
    # )
    # discovery.add_argument(
    #     "--features",
    #     default="10-40-10",
    #     help="SiteGA feature-count grid",
    # )
    # SITEGA-DISABLED-END
    discovery.add_argument("--meme-command")
    discovery.add_argument("--streme-command")
    discovery.add_argument(
        "--meme2meme-command",
        help="MEME Suite meme2meme used to normalize MEME and STREME output",
    )
    discovery.add_argument("--bamm-command")
    # SITEGA-DISABLED: discovery.add_argument("--sitega-command")
    discovery.add_argument(
        "--slimdimont-command",
        help="slimdimont launcher; trains both the dimont and the slim model",
    )
    discovery.add_argument("--java-xmx", default="4G")
    discovery.add_argument("--meme-objfun", default="classic")
    discovery.add_argument("--meme-mod", default="zoops")
    discovery.add_argument("--meme-minsites", type=int)
    discovery.add_argument("--meme-maxsites", type=int)
    discovery.add_argument("--meme-seed", type=int)
    discovery.add_argument("--jstacs-position-tag", default="position")
    discovery.add_argument("--jstacs-value-tag", default="value")
    discovery.add_argument("--jstacs-bg-order", type=int, default=-1)
    discovery.add_argument(
        "--dimont-order",
        type=int,
        default=0,
        help=f"Markov order (0..{DIMONT_MAX_ORDER}) of the dimont motif model; "
        "0 is a PWM",
    )
    discovery.add_argument(
        "--slim-distance",
        type=int,
        default=5,
        help="number of preceding positions a position of the slim (LSlim) "
        "motif model may depend on (at least 1)",
    )
    discovery.add_argument("--jstacs-ess", type=float, default=4.0)
    discovery.add_argument("--jstacs-starts", type=int, default=20)
    discovery.add_argument(
        "--jstacs-modify", action=argparse.BooleanOptionalAction, default=True
    )
    discovery.add_argument(
        "--signal-bed",
        help="BED/narrowPeak table with the peak signal for dimont and slim; "
        "its name column (4) must match the foreground FASTA names or their "
        "part before '::'. Without it the signal decreases along the "
        "foreground FASTA, which must then be sorted from the strongest peak "
        "to the weakest",
    )
    discovery.add_argument(
        "--signal-column",
        type=int,
        help="1-based signal column of --signal-bed (default: 7, signalValue, "
        "for .narrowPeak/.broadPeak files; 5, the score, for other BED files)",
    )

    evaluation = parser.add_argument_group("evaluation")
    evaluation.add_argument("-f", "--fpr", type=float, default=0.001)
    evaluation.add_argument(
        "-b", "--background-type", choices=["sites", "peaks"], default="peaks"
    )
    evaluation.add_argument(
        "-m",
        "--metric",
        choices=["auROC", "auPRC", "pauROC", "pauPRC"],
        default="pauROC",
    )
    evaluation.add_argument(
        "--validation-metric-threshold",
        type=float,
        help="explicit validation gate threshold for --metric; overrides null calibration",
    )
    evaluation.add_argument(
        "--validation-alpha",
        type=float,
        default=0.05,
        help="family-wise alpha for null validation gate (default: 0.05)",
    )
    evaluation.add_argument(
        "--null-shuffles",
        type=int,
        default=20,
        help="number of composition-preserving shuffles for null calibration (default: 20)",
    )

    split = parser.add_argument_group("data split and confirmation")
    split.add_argument(
        "--split-ratios",
        default="0.6,0.2,0.2",
        help="train,validation,test sequence fractions (default: 0.6,0.2,0.2)",
    )
    split.add_argument(
        "--split-groups",
        help="two-column table mapping sequence name to split group",
    )
    split.add_argument(
        "--min-eval-peaks",
        type=int,
        default=100,
        help="minimum validation and test peaks for holdout mode (default: 100)",
    )
    split.add_argument(
        "--split-mode",
        choices=["auto", "holdout", "cv"],
        default="auto",
        help="split mode; auto falls back to repeated CV for small batches",
    )
    split.add_argument(
        "--cv-repeats",
        type=int,
        default=2,
        help="repeated splits in CV fallback (default: 2)",
    )
    split.add_argument(
        "--cv-train-fraction",
        type=float,
        default=0.8,
        help="training fraction inside each CV split (default: 0.8)",
    )
    split.add_argument(
        "--confirmation-top-k",
        type=int,
        default=10,
        help="maximum validation candidates sent to confirmation (default: 10)",
    )
    split.add_argument(
        "--confirmation-splits",
        type=int,
        default=2,
        help="number of non-test confirmation splits (default: 2)",
    )
    split.add_argument(
        "--confirmation-train-fraction",
        type=float,
        default=0.7,
        help="training fraction inside each confirmation split (default: 0.7)",
    )
    split.add_argument(
        "--confirmation-min-fraction",
        type=float,
        default=1.0,
        help="required rediscovery fraction for confirmed tier (default: 1.0)",
    )
    split.add_argument(
        "--include-exploratory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include validation-passing candidates not confirmed by stability",
    )

    comparison = parser.add_argument_group("motif comparison")
    comparison.add_argument(
        "--comparison-backend", choices=["mimosa", "tomtom"], default="mimosa"
    )
    comparison.add_argument(
        "--comparison-criterion",
        choices=["score", "p-value"],
        help="default: score for Mimosa; BH-adjusted p-value for Tomtom",
    )
    comparison.add_argument("--comparison-threshold", type=float)
    comparison.add_argument(
        "--mimosa-search-range",
        type=int,
        help="Mimosa alignment search range (default: 10)",
    )
    comparison.add_argument("--mimosa-null-distribution", help=argparse.SUPPRESS)
    comparison.add_argument(
        "--mimosa-mc-replicates",
        type=int,
        help="direct Monte Carlo replicates (default: 500)",
    )
    comparison.add_argument("--mimosa-mc-seed", type=int)
    comparison.add_argument("--tomtom-command")

    other = parser.add_argument_group("other")
    other.add_argument("--jobs", type=int, default=1)
    other.add_argument(
        "--seed",
        type=int,
        default=127,
        help="base seed for data splits, null calibration and confirmation "
        "(default: 127)",
    )
    other.add_argument("-v", "--verbose", action="store_true")
    return parser


def _resolve_jobs(jobs: int) -> int:
    return (os.cpu_count() or 1) if jobs == -1 else jobs


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.jobs == 0 or args.jobs < -1:
        parser.error("--jobs must be -1 or a positive integer")
    if args.nmotifs < 1:
        parser.error("--nmotifs must be positive")
    if not 0 <= args.fpr <= 1:
        parser.error("--fpr must lie in [0, 1]")
    args.comparison_criterion = args.comparison_criterion or (
        "p-value" if args.comparison_backend == "tomtom" else "score"
    )
    if args.mimosa_null_distribution is not None:
        parser.error(
            "--mimosa-null-distribution was removed; use --mimosa-mc-replicates and --mimosa-mc-seed"
        )
    if (args.mimosa_mc_replicates is not None or args.mimosa_mc_seed is not None) and (
        args.comparison_backend != "mimosa" or args.comparison_criterion != "p-value"
    ):
        parser.error("Mimosa MC options require Mimosa p-value comparison")
    if args.mimosa_mc_replicates is not None and args.mimosa_mc_replicates < 1:
        parser.error("--mimosa-mc-replicates must be positive")
    if args.mimosa_mc_seed is not None and args.mimosa_mc_seed < 0:
        parser.error("--mimosa-mc-seed must be non-negative")
    if args.comparison_backend == "tomtom":
        if args.comparison_criterion != "p-value":
            parser.error("Tomtom requires --comparison-criterion p-value")
        if (
            args.mimosa_null_distribution is not None
            or args.mimosa_search_range is not None
        ):
            parser.error(
                "Tomtom does not accept --mimosa-null-distribution or --mimosa-search-range"
            )
    elif args.tomtom_command is not None:
        parser.error("--tomtom-command requires --comparison-backend tomtom")
    if args.mimosa_search_range is not None and args.mimosa_search_range < 0:
        parser.error("--mimosa-search-range must be non-negative")
    if args.comparison_threshold is not None:
        if not isfinite(args.comparison_threshold):
            parser.error("--comparison-threshold must be finite")
        if (
            args.comparison_criterion == "p-value"
            and not 0 <= args.comparison_threshold <= 1
        ):
            parser.error("p-value --comparison-threshold must lie in [0, 1]")
    # SITEGA-DISABLED: SiteGA --lpd validation
    # if args.tool == "sitega" and not 1 <= args.lpd <= 6:
    #     parser.error("--lpd must be between 1 and 6")
    # SITEGA-DISABLED-END
    if args.signal_bed is None and args.signal_column is not None:
        parser.error("--signal-column requires --signal-bed")
    if args.signal_bed is not None and args.tool not in ("dimont", "slim"):
        parser.error("--signal-bed is only used by the dimont and slim tools")
    if args.signal_column is not None and args.signal_column < 5:
        parser.error("--signal-column must be 5 or greater")
    if args.tool in ("dimont", "slim"):
        try:
            lengths = parse_range(args.length)
        except ValueError as exc:
            parser.error(f"--length: {exc}")
        if min(lengths) < SLIMDIMONT_MIN_MOTIF_LENGTH:
            parser.error(
                f"--length must be at least {SLIMDIMONT_MIN_MOTIF_LENGTH} "
                f"for {args.tool}"
            )
        if not 1 <= args.jstacs_starts <= MAX_JSTACS_STARTS:
            parser.error(f"--jstacs-starts must be between 1 and {MAX_JSTACS_STARTS}")
    if args.tool == "dimont" and not 0 <= args.dimont_order <= DIMONT_MAX_ORDER:
        parser.error(f"--dimont-order must be between 0 and {DIMONT_MAX_ORDER}")
    if args.tool == "slim" and args.slim_distance < 1:
        parser.error("--slim-distance must be at least 1")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    try:
        train, validation, test = parse_split_ratios(args.split_ratios)
        SplitSettings(
            train_fraction=train,
            validation_fraction=validation,
            test_fraction=test,
            seed=args.seed,
            min_eval_peaks=args.min_eval_peaks,
            mode=args.split_mode,
            cv_repeats=args.cv_repeats,
            cv_train_fraction=args.cv_train_fraction,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.validation_metric_threshold is not None and not isfinite(
        args.validation_metric_threshold
    ):
        parser.error("--validation-metric-threshold must be finite")
    if not 0 < args.validation_alpha < 1:
        parser.error("--validation-alpha must lie strictly between 0 and 1")
    if args.null_shuffles < 1:
        parser.error("--null-shuffles must be positive")
    if args.confirmation_top_k < 1:
        parser.error("--confirmation-top-k must be positive")
    if args.confirmation_splits < 1:
        parser.error("--confirmation-splits must be positive")
    if not 0 < args.confirmation_train_fraction < 1:
        parser.error("--confirmation-train-fraction must lie strictly between 0 and 1")
    if not 0 <= args.confirmation_min_fraction <= 1:
        parser.error("--confirmation-min-fraction must lie in [0, 1]")
    if args.split_groups is not None:
        if not os.path.isfile(args.split_groups):
            parser.error(f"--split-groups file not found: {args.split_groups}")
        try:
            read_group_table(args.split_groups)
        except ValueError as exc:
            parser.error(str(exc))


def _command_exists(command: str) -> bool:
    return os.path.isfile(command) or shutil.which(command) is not None


@dataclass(frozen=True)
class CommandRequirement:
    """An executable a discovery tool resolves from CLI/env/PATH."""

    label: str
    default: str
    cli_attr: str
    env_var: str | None


_SLIMDIMONT_REQUIREMENT = CommandRequirement(
    "SlimDimont",
    DEFAULT_SLIMDIMONT_COMMAND,
    "slimdimont_command",
    "HORDEMOTIFS_SLIMDIMONT_COMMAND",
)
_MEME2MEME_REQUIREMENT = CommandRequirement(
    "meme2meme",
    DEFAULT_MEME2MEME_COMMAND,
    "meme2meme_command",
    "HORDEMOTIFS_MEME2MEME_COMMAND",
)

TOOL_COMMANDS: dict[str, tuple[CommandRequirement, ...]] = {
    "streme": (
        CommandRequirement(
            "STREME",
            DEFAULT_STREME_COMMAND,
            "streme_command",
            "HORDEMOTIFS_STREME_COMMAND",
        ),
        _MEME2MEME_REQUIREMENT,
    ),
    "meme": (
        CommandRequirement(
            "MEME", DEFAULT_MEME_COMMAND, "meme_command", "HORDEMOTIFS_MEME_COMMAND"
        ),
        _MEME2MEME_REQUIREMENT,
    ),
    "bamm": (
        CommandRequirement(
            "STREME",
            DEFAULT_STREME_COMMAND,
            "streme_command",
            "HORDEMOTIFS_STREME_COMMAND",
        ),
        _MEME2MEME_REQUIREMENT,
        CommandRequirement(
            "BaMMmotif",
            DEFAULT_BAMM_COMMAND,
            "bamm_command",
            "HORDEMOTIFS_BAMM_COMMAND",
        ),
    ),
    # SITEGA-DISABLED: SiteGA command requirement
    # "sitega": (
    #     CommandRequirement(
    #         "SiteGA",
    #         DEFAULT_SITEGA_COMMAND,
    #         "sitega_command",
    #         "HORDEMOTIFS_SITEGA_COMMAND",
    #     ),
    # ),
    # SITEGA-DISABLED-END
    "dimont": (_SLIMDIMONT_REQUIREMENT,),
    "slim": (_SLIMDIMONT_REQUIREMENT,),
}


def check_dependencies(args: argparse.Namespace) -> None:
    requirements = TOOL_COMMANDS.get(args.tool, ())
    if args.comparison_backend == "tomtom":
        requirements += (
            CommandRequirement(
                "Tomtom", "tomtom", "tomtom_command", "HORDEMOTIFS_TOMTOM_COMMAND"
            ),
        )
    for requirement in requirements:
        command = resolve_command(
            requirement.default,
            explicit=getattr(args, requirement.cli_attr),
            env_var=requirement.env_var,
        )
        if not _command_exists(command):
            raise RuntimeError(f"{requirement.label} dependency missing: {command}")


def _build_streme(args: argparse.Namespace) -> MotifDiscoveryTool:
    return StremeDiscoveryTool(
        args.streme_command,
        meme2meme_command=args.meme2meme_command,
    )


def _build_meme(args: argparse.Namespace) -> MotifDiscoveryTool:
    return MemeDiscoveryTool(
        command=args.meme_command,
        objfun=args.meme_objfun,
        model=args.meme_mod,
        minsites=args.meme_minsites,
        maxsites=args.meme_maxsites,
        seed=args.meme_seed,
        threads=1,
        meme2meme_command=args.meme2meme_command,
    )


def _build_bamm(args: argparse.Namespace) -> MotifDiscoveryTool:
    return BammDiscoveryTool(
        args.bamm_command,
        args.streme_command,
        meme2meme_command=args.meme2meme_command,
    )


def _read_signals(args: argparse.Namespace) -> dict[str, float] | None:
    if args.signal_bed is None:
        return None
    return read_peak_signals(args.signal_bed, args.signal_column)


def _build_dimont(args: argparse.Namespace) -> MotifDiscoveryTool:
    return DimontDiscoveryTool(
        command=args.slimdimont_command,
        order=args.dimont_order,
        java_xmx=args.java_xmx,
        threads=1,
        position_tag=args.jstacs_position_tag,
        value_tag=args.jstacs_value_tag,
        bg_order=args.jstacs_bg_order,
        ess=args.jstacs_ess,
        starts=args.jstacs_starts,
        modify=args.jstacs_modify,
        signals=_read_signals(args),
    )


def _build_slim(args: argparse.Namespace) -> MotifDiscoveryTool:
    return SlimDiscoveryTool(
        command=args.slimdimont_command,
        distance=args.slim_distance,
        java_xmx=args.java_xmx,
        threads=1,
        position_tag=args.jstacs_position_tag,
        value_tag=args.jstacs_value_tag,
        bg_order=args.jstacs_bg_order,
        ess=args.jstacs_ess,
        starts=args.jstacs_starts,
        modify=args.jstacs_modify,
        signals=_read_signals(args),
    )


# SITEGA-DISABLED: SiteGA tool builder
# def _build_sitega(args: argparse.Namespace) -> MotifDiscoveryTool:
#     return SitegaDiscoveryTool(args.sitega_command, 1, args.seed)
# SITEGA-DISABLED-END


TOOL_BUILDERS: dict[str, Callable[[argparse.Namespace], MotifDiscoveryTool]] = {
    "streme": _build_streme,
    "meme": _build_meme,
    "bamm": _build_bamm,
    "dimont": _build_dimont,
    "slim": _build_slim,
    # SITEGA-DISABLED: "sitega": _build_sitega,
}


def setup_discovery_tool(args: argparse.Namespace) -> MotifDiscoveryTool:
    try:
        builder = TOOL_BUILDERS[args.tool]
    except KeyError:
        raise ValueError(f"unknown discovery tool: {args.tool}") from None
    return builder(args)


def setup_discovery_params(args: argparse.Namespace) -> dict[str, list[int]]:
    params = {"length": parse_range(args.length)}
    if args.tool == "bamm":
        params["order"] = parse_range(args.order)
    # SITEGA-DISABLED: SiteGA discovery grid (--lpd, --features)
    # if args.tool == "sitega":
    #     params["lpd"] = [args.lpd]
    #     params["features"] = parse_range(args.features)
    # SITEGA-DISABLED-END
    return params


def setup_evaluator(args: argparse.Namespace) -> PerformanceEvaluator:
    return PerformanceEvaluator(args.background_type)


def main_cli(argv: list[str] | None = None) -> None:
    parser = create_arg_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    check_dependencies(args)
    discovery_params = setup_discovery_params(args)
    train, validation, test = parse_split_ratios(args.split_ratios)
    split_settings = SplitSettings(
        train_fraction=train,
        validation_fraction=validation,
        test_fraction=test,
        seed=args.seed,
        min_eval_peaks=args.min_eval_peaks,
        mode=args.split_mode,
        cv_repeats=args.cv_repeats,
        cv_train_fraction=args.cv_train_fraction,
    )
    split_groups = (
        read_group_table(args.split_groups) if args.split_groups is not None else None
    )
    signals = _read_signals(args)
    if args.verbose:
        print(f"Discovery tool: {args.tool}")
        print(f"Discovery parameters: {discovery_params}")
        print(f"Split: {split_settings}")
        print(f"Jobs: {_resolve_jobs(args.jobs)}")

    pipeline = DeNovoPipeline(
        discovery_tool=setup_discovery_tool(args),
        evaluator=setup_evaluator(args),
        comparison_criterion=args.comparison_criterion,
        comparison_threshold=args.comparison_threshold,
        mimosa_mc_replicates=args.mimosa_mc_replicates,
        mimosa_mc_seed=args.mimosa_mc_seed,
        fpr_threshold=args.fpr,
        number_of_motifs=args.nmotifs,
        jobs=_resolve_jobs(args.jobs),
        mimosa_search_range=args.mimosa_search_range,
        comparison_backend=args.comparison_backend,
        tomtom_command=args.tomtom_command,
        split_settings=split_settings,
        split_groups=split_groups,
        signals=signals,
        null_shuffles=args.null_shuffles,
        validation_metric_threshold=args.validation_metric_threshold,
        validation_alpha=args.validation_alpha,
        confirmation_top_k=args.confirmation_top_k,
        confirmation_splits=args.confirmation_splits,
        confirmation_train_fraction=args.confirmation_train_fraction,
        confirmation_min_fraction=args.confirmation_min_fraction,
        include_exploratory=args.include_exploratory,
    )
    pipeline.run(
        args.foreground,
        args.background,
        args.promoters,
        args.output,
        discovery_params,
        args.metric,
    )


if __name__ == "__main__":
    main_cli()
