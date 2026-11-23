"""External Tomtom comparison of deterministic Mimosa PFM projections."""

from __future__ import annotations

import csv
import json
import re
import tempfile
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

from mimosa import EncodedSequences, MotifModel

from .external import resolve_command, run_checked
from .io import reconstruct_meme_counts, write_meme

TOMTOM_OPTIONS = (
    "-dist",
    "ed",
    "-motif-pseudo",
    "0.1",
    "-min-overlap",
    "1",
    "-thresh",
    "1",
)


@dataclass(frozen=True, slots=True)
class TomtomResult:
    """Tomtom statistics; adj_p_value is MotifHORDE's explicit BH adjustment."""

    p_value: float
    e_value: float
    q_value: float
    offset: int
    overlap: int
    orientation: str
    adj_p_value: float | None = None


def tomtom_command(explicit: str | None = None) -> str:
    return resolve_command("tomtom", explicit, "HORDEMOTIFS_TOMTOM_COMMAND")


def tomtom_version(command: str) -> str:
    value = run_checked([command, "-version"]).stdout.strip()
    if not re.fullmatch(r"\d+\.\d+(?:\.\d+)?(?:[\w.+-]*)", value):
        raise ValueError(f"Invalid Tomtom version output: {value!r}")
    return value


def read_results(
    path: Path, query_widths: dict[str, int], target_widths: dict[str, int]
) -> dict[tuple[str, str], TomtomResult]:
    """Require exactly one valid row for every requested directed pair."""
    columns = {
        "Query_ID",
        "Target_ID",
        "Optimal_offset",
        "p-value",
        "E-value",
        "q-value",
        "Overlap",
        "Orientation",
    }
    results = {}
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(
            (line for line in handle if line.strip() and not line.startswith("#")),
            delimiter="\t",
        )
        if reader.fieldnames is None or not columns.issubset(reader.fieldnames):
            raise ValueError("Invalid Tomtom TSV header")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("Duplicate Tomtom TSV columns")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Malformed Tomtom TSV row")
            key = (row["Query_ID"], row["Target_ID"])
            if key[0] not in query_widths or key[1] not in target_widths:
                raise ValueError(f"Unknown Tomtom motif ID: {key}")
            if key in results:
                raise ValueError(f"Duplicate Tomtom pair: {key}")
            result = TomtomResult(
                p_value=float(row["p-value"]),
                e_value=float(row["E-value"]),
                q_value=float(row["q-value"]),
                offset=int(row["Optimal_offset"]),
                overlap=int(row["Overlap"]),
                orientation=row["Orientation"],
            )
            if not all(
                isfinite(v) for v in (result.p_value, result.e_value, result.q_value)
            ):
                raise ValueError(f"Non-finite Tomtom significance: {key}")
            if not (
                0 <= result.p_value <= 1
                and 0 <= result.q_value <= 1
                and result.e_value >= 0
            ):
                raise ValueError(f"Invalid Tomtom significance: {key}")
            if result.orientation not in {"+", "-"}:
                raise ValueError(f"Invalid Tomtom orientation: {key}")
            # Tomtom offset is the start of the query relative to the target.
            qw, tw = query_widths[key[0]], target_widths[key[1]]
            expected_overlap = min(tw, result.offset + qw) - max(0, result.offset)
            if result.overlap < 1 or result.overlap != expected_overlap:
                raise ValueError(f"Invalid Tomtom alignment geometry: {key}")
            results[key] = result
    if len(results) != len(query_widths) * len(target_widths):
        raise ValueError("Incomplete Tomtom results: missing requested pairs")
    return results


def compare_models(
    queries: list[MotifModel],
    targets: list[MotifModel],
    sequences: EncodedSequences,
    command: str,
) -> list[list[TomtomResult]]:
    """One external run per complete query/target set, in input order."""
    if not queries:
        return []
    if not targets:
        return [[] for _ in queries]
    # Reuse each projection within this batch, including shared query/targets.
    projections = {}
    for model in [*queries, *targets]:
        if id(model) not in projections:
            projections[id(model)] = reconstruct_meme_counts(model, sequences)
    qwidths = {f"q{i}": model.motif_length for i, model in enumerate(queries)}
    twidths = {f"t{i}": model.motif_length for i, model in enumerate(targets)}
    with tempfile.TemporaryDirectory(prefix="motifhorde_tomtom_") as directory:
        root = Path(directory)
        for name, models, widths in (
            ("queries", queries, qwidths),
            ("targets", targets, twidths),
        ):
            write_meme(
                [projections[id(model)][0] for model in models],
                [
                    (key, width, projections[id(model)][1])
                    for (key, width), model in zip(widths.items(), models, strict=True)
                ],
                root / f"{name}.meme",
            )
        output = root / "results"
        run_checked(
            [
                command,
                *TOMTOM_OPTIONS,
                "-o",
                str(output),
                str(root / "queries.meme"),
                str(root / "targets.meme"),
            ]
        )
        path = output / "tomtom.tsv"
        if not path.is_file():
            raise ValueError("Tomtom did not produce tomtom.tsv")
        results = read_results(path, qwidths, twidths)
    return [[results[q, t] for t in twidths] for q in qwidths]


def append_report(
    path: Path,
    queries: list[str],
    targets: list[str],
    rows: list[list[TomtomResult]],
    families: list[list[int]],
) -> None:
    """Persist raw diagnostics and the exact BH families as versioned JSONL.

    Only the sequential comparison stage writes this run-scoped report.
    Positional indices distinguish even records with identical model names.
    """
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "schema_version": 1,
                    "backend": "tomtom",
                    "queries": queries,
                    "targets": targets,
                    "families": families,
                    "results": [[asdict(result) for result in row] for row in rows],
                },
                allow_nan=False,
            )
            + "\n"
        )
