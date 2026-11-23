"""Local I/O missing from Mimosa: discovery FASTA variants and MEME export."""

from __future__ import annotations

import logging
import math
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from mimosa import (
    BestPerSequence,
    EncodedSequences,
    MotifModel,
    TopFractionHits,
    build_pcm,
    extract_site_matrix,
    pcm_to_pfm,
    read_fasta,
    select_sites,
    site_start_offset,
)

# narrowPeak/broadPeak keep signalValue in column 7; plain BED keeps its score in
# column 5. Columns 1-4 hold the coordinates and the peak name.
PEAK_SIGNAL_COLUMN = 7
BED_SCORE_COLUMN = 5
_PEAK_SUFFIXES = {".narrowpeak", ".broadpeak"}
_BED_NAME_COLUMN = 4
# bedtools getfasta -name+ writes ``<name>::<chrom>:<start>-<end>(<strand>)``.
_NAME_COORDINATES_SEPARATOR = "::"
_NUCLEOTIDE_CODES = 4  # Mimosa codes A, C, G, T as 0-3 and everything else as 4.

logger = logging.getLogger(__name__)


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
    """Return one Jstacs signal per foreground sequence.

    Jstacs turns the signal into rank-based weights where a larger value means
    higher confidence. Without a table the signal strictly decreases along the
    file, which assumes the FASTA is sorted from the strongest to the weakest
    peak.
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
    return values


def fill_non_acgt(row: np.ndarray) -> np.ndarray | None:
    """Replace every symbol other than A, C, G, T by a random nucleotide.

    Jstacs rejects any other symbol. The replacements are drawn with the
    nucleotide frequencies of the same sequence, from a generator seeded by the
    sequence itself, so a sequence is always filled the same way. Returns
    ``None`` for a sequence without a single A, C, G, or T, whose frequencies
    are undefined.
    """
    codes = np.asarray(row, dtype=np.uint8)
    unknown = codes >= _NUCLEOTIDE_CODES
    counts = np.bincount(codes[~unknown], minlength=_NUCLEOTIDE_CODES)
    if counts.sum() == 0:
        return None
    if not unknown.any():
        return codes
    rng = np.random.default_rng(zlib.crc32(codes.tobytes()))
    filled = codes.copy()
    filled[unknown] = rng.choice(
        _NUCLEOTIDE_CODES, size=int(unknown.sum()), p=counts / counts.sum()
    )
    return filled


def _fill_records(
    rows: Sequence[np.ndarray], names: Sequence[str], label: str
) -> list[tuple[int, np.ndarray]]:
    """Fill non-ACGT symbols and drop sequences without any nucleotide."""
    kept: list[tuple[int, np.ndarray]] = []
    dropped: list[str] = []
    for index, (row, name) in enumerate(zip(rows, names, strict=True)):
        filled = fill_non_acgt(row)
        if filled is None:
            dropped.append(name)
        else:
            kept.append((index, filled))
    if dropped:
        examples = ", ".join(repr(name) for name in dropped[:3])
        logger.warning(
            "%d of %d %s sequences contain no A, C, G, or T and are excluded "
            "from the Jstacs input (for example %s)",
            len(dropped),
            len(rows),
            label,
            examples,
        )
    if not kept:
        raise ValueError(f"all {label} sequences contain no A, C, G, or T")
    return kept


def _decode(row: np.ndarray) -> str:
    return "".join(np.array(["A", "C", "G", "T"], dtype="U1")[row])


def write_jstacs_fasta(
    input_fasta: str,
    output_fasta: str,
    position_tag: str = "position",
    value_tag: str = "value",
    signals: Mapping[str, float] | None = None,
) -> None:
    """Write peak FASTA records with Jstacs positional annotations.

    ``signals`` maps peak names to signal values (see ``read_peak_signals``).
    Without it the signal decreases along the file. Symbols other than A, C, G,
    T are filled randomly (see ``fill_non_acgt``); peaks without any
    nucleotide are excluded with a warning.
    """
    sequences, names = read_fasta(input_fasta)
    values = _sequence_signals(names, signals)
    kept = _fill_records(list(sequences), names, "peak")
    if len({values[index] for index, _ in kept}) < 2:
        raise ValueError(
            "signal values are constant, which Jstacs rejects; choose another "
            "signal column"
        )
    with open(output_fasta, "w", encoding="ascii") as handle:
        for index, row in kept:
            center = len(row) // 2
            handle.write(
                f"> {position_tag}: {center}; {value_tag}: {values[index]:.10g}\n"
            )
            handle.write(_decode(row))
            handle.write("\n")


def write_jstacs_background(input_fasta: str, output_fasta: str) -> None:
    """Write the background FASTA that SlimDimont reads through ``bg=``.

    SlimDimont gives these sequences zero weight for the bound class. Symbols
    other than A, C, G, T are filled randomly (see ``fill_non_acgt``);
    sequences without any nucleotide are excluded with a warning.
    """
    sequences, names = read_fasta(input_fasta)
    kept = _fill_records(list(sequences), names, "background")
    with open(output_fasta, "w", encoding="ascii") as handle:
        for position, (_, row) in enumerate(kept):
            handle.write(f">background_{position}\n")
            handle.write(_decode(row))
            handle.write("\n")


def reconstruct_meme_counts(
    model: MotifModel, sequences: EncodedSequences
) -> tuple[np.ndarray, int]:
    """Equivalent to reconstruct_pfm, retaining the observed site count.

    All selection, extraction and matrix construction use public Mimosa APIs.
    Return smoothed counts for the shared MEME writer, which normalizes them.
    """
    sites = select_sites(
        model, sequences, TopFractionHits(0.10, BestPerSequence()), strands="best"
    )
    if not len(sites):
        raise ValueError(f"No sites for MEME projection: {model.name}")
    matrix = extract_site_matrix(
        sequences, sites, model.motif_length, site_offset=site_start_offset(model)
    )
    pfm = pcm_to_pfm(build_pcm(matrix, model.motif_length), pseudocount=0.25)
    return pfm * len(sites), len(sites)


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
            if nsites <= 0 or np.any(matrix < 0):
                raise ValueError(
                    f"PFM for {name} requires positive nsites and non-negative counts"
                )
            if not np.allclose(matrix.sum(axis=0), nsites):
                raise ValueError(
                    f"PFM for {name} column sums must all equal nsites={nsites}"
                )
            handle.write(f"MOTIF {name}\n")
            handle.write(
                f"letter-probability matrix: alength= 4 w= {int(length)} "
                f"nsites= {int(nsites)} E= 0\n"
            )
            np.savetxt(handle, (matrix / nsites).T, fmt=" %.9f")
            handle.write("\n")
