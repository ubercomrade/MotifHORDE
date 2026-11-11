"""Local I/O missing from Mimosa: discovery FASTA variants and MEME export."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from mimosa import EncodedSequences, read_fasta

# narrowPeak/broadPeak keep signalValue in column 7; plain BED keeps its score in
# column 5. Columns 1-4 hold the coordinates and the peak name.
PEAK_SIGNAL_COLUMN = 7
BED_SCORE_COLUMN = 5
_PEAK_SUFFIXES = {".narrowpeak", ".broadpeak"}
_BED_NAME_COLUMN = 4
# bedtools getfasta -name+ writes ``<name>::<chrom>:<start>-<end>(<strand>)``.
_NAME_COORDINATES_SEPARATOR = "::"


def write_fasta(
    sequences: EncodedSequences,
    path: str | Path,
    names: Sequence[str] | None = None,
) -> None:
    """Write Mimosa sequences while preserving optional FASTA names."""
    labels = (
        tuple(names)
        if names is not None
        else tuple(f"seq{index}" for index in range(len(sequences)))
    )
    if len(labels) != len(sequences):
        raise ValueError("FASTA name count must match sequence count")

    decoder = np.array(["A", "C", "G", "T", "N"], dtype="U1")
    with open(path, "w", encoding="ascii") as handle:
        for name, row in zip(labels, sequences, strict=True):
            clipped = np.clip(row, 0, 4)
            handle.write(f">{name}\n")
            handle.write("".join(decoder[clipped]))
            handle.write("\n")


def default_signal_column(path: str | Path) -> int:
    """Return the signal column implied by a BED or narrowPeak file name."""
    suffix = Path(path).suffix.lower()
    return PEAK_SIGNAL_COLUMN if suffix in _PEAK_SUFFIXES else BED_SCORE_COLUMN


def read_peak_signals(path: str | Path, column: int | None = None) -> dict[str, float]:
    """Read ``peak name -> signal`` from a BED or narrowPeak table.

    ``column`` is 1-based. By default it is 7 (signalValue) for ``.narrowPeak``
    and ``.broadPeak`` files and 5 (score) for other BED files. Peak names come
    from column 4 and must be unique.
    """
    column = default_signal_column(path) if column is None else column
    if column <= _BED_NAME_COLUMN:
        raise ValueError(
            "signal column must be 5 or greater: columns 1-4 hold the "
            "coordinates and the peak name"
        )
    signals: dict[str, float] = {}
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text or text.startswith(("#", "track", "browser")):
                continue
            fields = text.split("\t") if "\t" in text else text.split()
            if len(fields) < column:
                raise ValueError(
                    f"{path}:{number}: expected at least {column} columns, "
                    f"found {len(fields)}"
                )
            name = fields[_BED_NAME_COLUMN - 1]
            raw = fields[column - 1]
            try:
                value = float(raw)
            except ValueError:
                raise ValueError(
                    f"{path}:{number}: signal {raw!r} is not a number"
                ) from None
            if not math.isfinite(value):
                raise ValueError(f"{path}:{number}: signal {raw!r} is not finite")
            if name in signals:
                raise ValueError(f"{path}:{number}: duplicate peak name {name!r}")
            signals[name] = value
    if not signals:
        raise ValueError(f"{path}: no peak records found")
    return signals


def _sequence_signals(
    names: Sequence[str], signals: Mapping[str, float] | None
) -> list[float]:
    """Return one Jstacs signal per sequence.

    Jstacs turns the signal into rank-based weights where a larger value means
    higher confidence, and it rejects a constant annotation alphabet. Without a
    table the signal strictly decreases along the file, which assumes the FASTA
    is sorted from the strongest to the weakest peak.
    """
    if signals is None:
        return [float(len(names) - index) for index in range(len(names))]
    values: list[float] = []
    missing: list[str] = []
    for name in names:
        key = name if name in signals else name.split(_NAME_COORDINATES_SEPARATOR, 1)[0]
        if key in signals:
            values.append(signals[key])
        else:
            missing.append(name)
    if missing:
        examples = ", ".join(repr(name) for name in missing[:3])
        raise ValueError(
            f"no signal for {len(missing)} of {len(names)} sequences "
            f"(for example {examples}); FASTA names must equal the BED name "
            f"column or its part before {_NAME_COORDINATES_SEPARATOR!r}"
        )
    if len(set(values)) < 2:
        raise ValueError(
            "signal values are constant, which Jstacs rejects; choose another "
            "signal column"
        )
    return values


def write_jstacs_fasta(
    input_fasta: str,
    output_fasta: str,
    position_tag: str = "position",
    value_tag: str = "value",
    signals: Mapping[str, float] | None = None,
) -> None:
    """Write FASTA records with Jstacs positional annotations.

    ``signals`` maps peak names to signal values (see ``read_peak_signals``).
    Without it the signal decreases along the file.
    """
    sequences, names = read_fasta(input_fasta)
    values = _sequence_signals(names, signals)
    decoder = np.array(["A", "C", "G", "T", "N"], dtype="U1")

    with open(output_fasta, "w", encoding="ascii") as handle:
        for value, row in zip(values, sequences, strict=True):
            clipped = np.clip(row, 0, 4)
            center = len(row) // 2
            handle.write(f"> {position_tag}: {center}; {value_tag}: {value:.10g}\n")
            handle.write("".join(decoder[clipped]))
            handle.write("\n")


def write_meme(
    motifs: Sequence[np.ndarray],
    records: Sequence[tuple[str, int, int]],
    path: str | Path,
) -> None:
    """Write PFMs to a minimal MEME formatted file.

    Each record is ``(name, length, nsites)``; nsites must match every
    PFM column sum, otherwise the reconstructed site counts diverged.
    """
    if len(motifs) != len(records):
        raise ValueError("MEME motif metadata count must match motif count")

    with open(path, "w", encoding="ascii") as handle:
        handle.write("MEME version 4\n\n")
        handle.write("ALPHABET= ACGT\n\n")
        handle.write("strands: + -\n\n")
        handle.write("Background letter frequencies\n")
        handle.write("A 0.25 C 0.25 G 0.25 T 0.25\n\n")

        for pfm, entry in zip(motifs, records, strict=True):
            name, length, nsites = entry
            matrix = np.asarray(pfm, dtype=np.float32)
            if matrix.shape != (4, int(length)):
                raise ValueError(f"PFM for {name} must have shape (4, length)")
            if not np.all(np.isfinite(matrix)):
                raise ValueError(f"PFM for {name} contains non-finite values")
            if not np.allclose(matrix.sum(axis=0), nsites):
                raise ValueError(
                    f"PFM for {name} column sums must all equal nsites={nsites}"
                )
            handle.write(f"MOTIF {name}\n")
            handle.write(
                f"letter-probability matrix: alength= 4 w= {int(length)} "
                f"nsites= {int(nsites)} E= 0\n"
            )
            np.savetxt(handle, matrix.T, fmt=" %.6f")
            handle.write("\n")
