from __future__ import annotations

import re

import numpy as np
import pytest

from motifhorde.io import write_meme
from mimosa import read_model


def _pfm(nsites: float) -> np.ndarray:
    return np.full((4, 3), nsites / 4.0, dtype=np.float32)


def test_write_meme_reports_real_nsites(tmp_path):
    path = tmp_path / "export.meme"

    write_meme([_pfm(6.0)], [("Motif", 3, 6)], path)

    match = re.search(r"nsites= (\d+)", path.read_text())
    assert match is not None
    assert int(match.group(1)) == 6
    matrix = np.loadtxt(path, skiprows=12)
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0)
    assert read_model(path, format="meme").motif_length == 3


def test_write_meme_rejects_divergent_column_sums(tmp_path):
    broken = _pfm(6.0)
    broken[:, 2] *= 2.0

    with pytest.raises(ValueError, match="column sums"):
        write_meme([broken], [("Motif", 3, 9)], tmp_path / "export.meme")


@pytest.mark.parametrize("nsites", [0, -1])
def test_write_meme_rejects_nonpositive_site_counts(tmp_path, nsites):
    with pytest.raises(ValueError, match="positive nsites"):
        write_meme([_pfm(nsites)], [("Motif", 3, nsites)], tmp_path / "export.meme")


def test_write_meme_rejects_negative_counts(tmp_path):
    matrix = _pfm(6)
    matrix[0, 0], matrix[1, 0] = -1, 4
    with pytest.raises(ValueError, match="non-negative"):
        write_meme([matrix], [("Motif", 3, 6)], tmp_path / "export.meme")
