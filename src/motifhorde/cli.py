"""Command-line interface for MotifHORDE."""

from __future__ import annotations

import argparse
import os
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
    DEFAULT_MEME_COMMAND,
    # SITEGA-DISABLED: DEFAULT_SITEGA_COMMAND,
    DEFAULT_SLIMDIMONT_COMMAND,
    DEFAULT_STREME_COMMAND,
    resolve_command,
)
from .io import read_peak_signals
from .pipeline import DeNovoPipeline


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


def create_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MotifHORDE de novo motif discovery with odd/even bootstrap validation"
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
        help="base seed for bootstrap tasks; currently has no effect for any "
        "enabled discovery tool",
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

TOOL_COMMANDS: dict[str, tuple[CommandRequirement, ...]] = {
    "streme": (
        CommandRequirement(
            "STREME",
            DEFAULT_STREME_COMMAND,
            "streme_command",
            "HORDEMOTIFS_STREME_COMMAND",
        ),
    ),
    "meme": (
        CommandRequirement(
            "MEME", DEFAULT_MEME_COMMAND, "meme_command", "HORDEMOTIFS_MEME_COMMAND"
        ),
    ),
    "bamm": (
        CommandRequirement(
            "STREME",
            DEFAULT_STREME_COMMAND,
            "streme_command",
            "HORDEMOTIFS_STREME_COMMAND",
        ),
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
    return StremeDiscoveryTool(args.streme_command)


def _build_meme(args: argparse.Namespace) -> MotifDiscoveryTool:
    return MemeDiscoveryTool(
        command=args.meme_command,
        objfun=args.meme_objfun,
        model=args.meme_mod,
        minsites=args.meme_minsites,
        maxsites=args.meme_maxsites,
        seed=args.meme_seed,
        threads=1,
    )


def _build_bamm(args: argparse.Namespace) -> MotifDiscoveryTool:
    return BammDiscoveryTool(args.bamm_command, args.streme_command)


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
    if args.verbose:
        print(f"Discovery tool: {args.tool}")
        print(f"Discovery parameters: {discovery_params}")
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
        seed=args.seed,
        mimosa_search_range=args.mimosa_search_range,
        comparison_backend=args.comparison_backend,
        tomtom_command=args.tomtom_command,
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
