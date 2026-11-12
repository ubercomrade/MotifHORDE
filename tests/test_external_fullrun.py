from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import pytest

from motifhorde.discovery import (
    DimontDiscoveryTool,
    MemeDiscoveryTool,
    SlimDiscoveryTool,
)
from motifhorde.external import DEFAULT_SLIMDIMONT_COMMAND, resolve_command

pytestmark = [pytest.mark.external, pytest.mark.fullrun]


def _require_fullrun(command_env: str) -> str:
    if os.environ.get("HORDEMOTIFS_RUN_FULLRUN") != "1":
        pytest.skip("set HORDEMOTIFS_RUN_FULLRUN=1 to run external smoke tests")
    command = os.environ.get(command_env)
    if not command:
        pytest.skip(f"set {command_env} to run this external smoke test")
    return command


def _require_slimdimont() -> str:
    if os.environ.get("HORDEMOTIFS_RUN_FULLRUN") != "1":
        pytest.skip("set HORDEMOTIFS_RUN_FULLRUN=1 to run external smoke tests")
    command = resolve_command(
        DEFAULT_SLIMDIMONT_COMMAND, env_var="HORDEMOTIFS_SLIMDIMONT_COMMAND"
    )
    if not (os.path.isfile(command) or shutil.which(command)):
        pytest.skip("slimdimont is not installed (conda install -c bioconda dimont)")
    return command


def _small_inputs() -> tuple[str, str]:
    root = Path(__file__).parent / "test_data" / "small_pipeline"
    return os.fspath(root / "foreground.fa"), os.fspath(root / "background.fa")


def test_meme_full_pipeline_smoke(tmp_path):
    command = _require_fullrun("HORDEMOTIFS_MEME_COMMAND")
    foreground, background = _small_inputs()
    models = MemeDiscoveryTool(command=command).discover(
        foreground,
        background,
        os.fspath(tmp_path),
        1,
        length=4,
    )
    assert len(models) == 1
    assert models[0].motif_length == 4


def _planted_site_inputs(root: Path) -> tuple[str, str]:
    """Write 100 random peaks with a planted site and 100 random negatives.

    Jstacs seeds its motifs with diverse 7-mers of the strongest peaks; the
    low-complexity ``small_pipeline`` sequences have too few of them and make
    Dimont 2.4.1 fail with a NullPointerException.
    """
    rng = random.Random(7)
    site = "TGACTCAT"

    def sequence() -> str:
        return "".join(rng.choice("ACGT") for _ in range(100))

    peaks = []
    for _ in range(100):
        start = 40 + rng.randrange(20)
        peak = sequence()
        peaks.append(peak[:start] + site + peak[start + len(site) :])
    foreground = root / "foreground.fa"
    background = root / "background.fa"
    foreground.write_text("".join(f">peak{i}\n{s}\n" for i, s in enumerate(peaks)))
    background.write_text("".join(f">neg{i}\n{sequence()}\n" for i in range(100)))
    return os.fspath(foreground), os.fspath(background)


@pytest.mark.parametrize(
    ("tool_cls", "kwargs"),
    [
        pytest.param(DimontDiscoveryTool, {}, id="dimont-pwm"),
        pytest.param(DimontDiscoveryTool, {"order": 2}, id="dimont-order-2"),
        pytest.param(SlimDiscoveryTool, {}, id="slim"),
    ],
)
def test_slimdimont_full_pipeline_smoke(tool_cls, kwargs, tmp_path):
    command = _require_slimdimont()
    foreground, background = _planted_site_inputs(tmp_path)
    output = tmp_path / "out"
    models = tool_cls(command=command, threads=1, starts=5, **kwargs).discover(
        foreground,
        background,
        os.fspath(output),
        1,
        length=10,
    )
    assert len(models) == 1
    assert models[0].motif_length == 10
    # The peaks and the background are separate inputs: bg= is not merged
    # into the annotated peak FASTA.
    annotated = (output / "train.annot.fa").read_text().splitlines()
    assert len(annotated) == 200
    assert not any("value: 0" in line for line in annotated)
    assert (output / "train.bg.fa").read_text().count(">") == 100
