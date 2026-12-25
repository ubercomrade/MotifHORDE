from __future__ import annotations

import json
import logging
import os
import stat
import subprocess

import pytest
from mimosa.errors import ModelFormatError

from motifhorde.discovery import (
    BammDiscoveryTool,
    DimontDiscoveryTool,
    MemeDiscoveryTool,
    SlimDiscoveryTool,
    StremeDiscoveryTool,
    _build_jstacs_args,
    _jstacs_model_paths,
)
from motifhorde.external import resolve_command, run_checked
from motifhorde.io import write_jstacs_fasta


def _executable(path, source):
    path.write_text("#!/usr/bin/env python3\n" + source)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _meme2meme_passthrough(tmp_path):
    return _executable(
        tmp_path / "meme2meme-fake",
        "import pathlib, sys\n"
        "sys.stdout.write(pathlib.Path(sys.argv[1]).read_text())\n",
    )


def _meme_text(*names, length=4):
    rows = "\n".join("0.25 0.25 0.25 0.25" for _ in range(length))
    return "\n".join(
        [
            "MEME version 4",
            "",
            "ALPHABET= ACGT",
            "",
            "strands: + -",
            "",
            *sum(
                (
                    [
                        f"MOTIF {name}",
                        f"letter-probability matrix: alength= 4 w= {length} nsites= 20 E= 0",
                        rows,
                        "",
                    ]
                    for name in names
                ),
                [],
            ),
        ]
    )


def _inputs(tmp_path):
    foreground = tmp_path / "foreground.fa"
    background = tmp_path / "background.fa"
    foreground.write_text(">f1\nACGTACGT\n>f2\nTTGACCAT\n")
    background.write_text(">b1\nTGCATGCA\n>b2\nGGATCCTA\n")
    return foreground, background


def _dimont_xml(length=1):
    parameters = "".join(
        f"<pos><parameter><symbol>{symbol}</symbol><value>0.25</value></parameter></pos>"
        for symbol in range(4)
    )
    positions = "".join(
        "<pos><parameterTree><root><treeElement>"
        f"<contextPos>{position}</contextPos><pars>{parameters}</pars>"
        "</treeElement></root></parameterTree></pos>"
        for position in range(length)
    )
    return (
        "<root><MarkovModelDiffSM><bayesianNetworkSF><trees>"
        f"{positions}</trees></bayesianNetworkSF></MarkovModelDiffSM></root>"
    )


def _slim_xml(length=6):
    # SlimDimont needs a motif length of at least 6 (see SLIMDIMONT_MIN_MOTIF_LENGTH).
    uniform = "<pos>0.25</pos>" * 4
    return (
        f"<root><SLIM><length>{length}</length>"
        "<componentMixtureParameters>"
        + "<pos><pos>1</pos></pos>" * length
        + "</componentMixtureParameters><ancestorMixtureParameters>"
        + "<pos><pos><pos>1</pos></pos></pos>" * length
        + "</ancestorMixtureParameters><dependencyParameters>"
        + f"<pos><pos><pos>{uniform}</pos></pos></pos>" * length
        + "</dependencyParameters></SLIM></root>"
    )


def test_meme_reads_standard_output_in_manifest_order(tmp_path):
    foreground, background = _inputs(tmp_path)
    command = _executable(
        tmp_path / "meme-fake",
        "import pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "root = pathlib.Path(args[args.index('-oc') + 1])\n"
        "(root / 'meme.txt').write_text(" + repr(_meme_text("Second", "First")) + ")\n",
    )

    models = MemeDiscoveryTool(
        command=os.fspath(command),
        meme2meme_command=os.fspath(_meme2meme_passthrough(tmp_path)),
    ).discover(
        os.fspath(foreground),
        os.fspath(background),
        os.fspath(tmp_path / "out"),
        2,
        length=4,
    )

    assert [(model.name, model.motif_length) for model in models] == [
        ("Meme-1", 4),
        ("Meme-2", 4),
    ]


def test_streme_reads_direct_meme_output(tmp_path):
    foreground, background = _inputs(tmp_path)
    command = _executable(
        tmp_path / "streme-fake",
        "print(" + repr(_meme_text("Only")) + ")\n",
    )

    models = StremeDiscoveryTool(
        command=os.fspath(command),
        meme2meme_command=os.fspath(_meme2meme_passthrough(tmp_path)),
    ).discover(
        os.fspath(foreground),
        os.fspath(background),
        os.fspath(tmp_path / "out"),
        1,
        length=4,
    )

    assert [(model.name, model.motif_length) for model in models] == [("Streme-1", 4)]


def test_bamm_runs_streme_then_reads_models(tmp_path):
    foreground, background = _inputs(tmp_path)
    streme = _executable(
        tmp_path / "streme-fake",
        "print(" + repr(_meme_text("PWM")) + ")\n",
    )
    bamm = _executable(
        tmp_path / "bamm-fake",
        "import pathlib, sys\n"
        "root = pathlib.Path(sys.argv[1])\n"
        "(root / 'bamm_motif_1.ihbcp').write_text('\\n\\n'.join(['0.25 0.25 0.25 0.25'] * 4))\n",
    )

    models = BammDiscoveryTool(
        bamm_command=os.fspath(bamm),
        streme_command=os.fspath(streme),
        meme2meme_command=os.fspath(_meme2meme_passthrough(tmp_path)),
    ).discover(
        os.fspath(foreground),
        os.fspath(background),
        os.fspath(tmp_path / "out"),
        1,
        length=4,
        order=0,
    )

    assert [(model.name, model.motif_length) for model in models] == [("Bamm-1", 4)]


def _argv_writer(tmp_path, name, xml):
    """A fake slimdimont that records its argv and input files, then writes a model."""
    return _executable(
        tmp_path / name,
        "import json, pathlib, sys\n"
        "args = dict(item.split('=', 1) for item in sys.argv[1:] if '=' in item)\n"
        "home = pathlib.Path(args['home'])\n"
        "home.joinpath('argv.json').write_text(json.dumps(sys.argv[1:]))\n"
        "home.joinpath(args['infix'] + '-model-1.xml').write_text(" + repr(xml) + ")\n",
    )


@pytest.mark.parametrize(
    ("tool", "kwargs", "infix", "motif_order", "xml"),
    [
        (DimontDiscoveryTool, {}, "dimont", 0, _dimont_xml(6)),
        (DimontDiscoveryTool, {"order": 2}, "dimont", 2, _dimont_xml(6)),
        (SlimDiscoveryTool, {}, "slim", -5, _slim_xml(6)),
        (SlimDiscoveryTool, {"distance": 3}, "slim", -3, _slim_xml(6)),
    ],
    ids=["dimont-pwm", "dimont-order-2", "slim-default", "slim-distance-3"],
)
def test_jstacs_adapters_run_slimdimont_with_the_sign_of_the_model(
    tmp_path, tool, kwargs, infix, motif_order, xml
):
    foreground, background = _inputs(tmp_path)
    command = _argv_writer(tmp_path, "slimdimont-fake", xml)
    output = tmp_path / "out"

    models = tool(command=os.fspath(command), **kwargs).discover(
        os.fspath(foreground),
        os.fspath(background),
        os.fspath(output),
        1,
        length=6,
    )

    assert [(model.name, model.motif_length) for model in models] == [
        (f"{infix.capitalize()}-1", 6)
    ]
    # The bioconda launcher takes JVM options first, then key=value arguments;
    # there is no `java -jar` and no JAR path. data= and bg= are bare names
    # because SlimDimont resolves them against home=.
    argv = json.loads((output / "argv.json").read_text())
    assert argv[:5] == [
        "-Djava.awt.headless=true",
        "-Xmx4G",
        f"home={output}",
        "data=train.annot.fa",
        "bg=train.bg.fa",
    ]
    assert f"infix={infix}" in argv
    assert f"motifOrder={motif_order}" in argv
    assert "modify=true" in argv
    assert "ess=4.0" in argv
    assert not any("jar" in item for item in argv)
    # The background is not merged into the peaks: it goes through bg=.
    peaks = (output / "train.annot.fa").read_text().splitlines()
    assert peaks[1::2] == ["ACGTACGT", "TTGACCAT"]
    assert (output / "train.bg.fa").read_text().splitlines()[1::2] == [
        "TGCATGCA",
        "GGATCCTA",
    ]


def test_jstacs_adapters_pass_the_tuning_options(tmp_path):
    foreground, background = _inputs(tmp_path)
    command = _argv_writer(tmp_path, "slimdimont-fake", _slim_xml(6))
    output = tmp_path / "out"

    SlimDiscoveryTool(
        command=os.fspath(command),
        java_xmx="2G",
        threads=3,
        bg_order=1,
        ess=2.5,
        starts=7,
        modify=False,
    ).discover(
        os.fspath(foreground), os.fspath(background), os.fspath(output), 1, length=6
    )

    argv = json.loads((output / "argv.json").read_text())
    for item in ("-Xmx2G", "bgOrder=1", "ess=2.5", "starts=7", "modify=false"):
        assert item in argv
    assert argv[-1] == "threads=3"


def test_jstacs_adapters_share_one_command_variable(tmp_path, monkeypatch):
    foreground, background = _inputs(tmp_path)
    command = _executable(tmp_path / "env-fake", "import sys\nsys.exit(5)\n")
    monkeypatch.setenv("HORDEMOTIFS_SLIMDIMONT_COMMAND", os.fspath(command))

    for tool in (DimontDiscoveryTool, SlimDiscoveryTool):
        with pytest.raises(RuntimeError, match="env-fake") as error:
            tool().discover(
                os.fspath(foreground),
                os.fspath(background),
                os.fspath(tmp_path / "out"),
                1,
                length=6,
            )
        assert "Return code: 5" in str(error.value)


@pytest.mark.parametrize("tool", [DimontDiscoveryTool, SlimDiscoveryTool])
def test_jstacs_adapters_reject_lengths_below_six_before_running(tmp_path, tool):
    foreground, background = _inputs(tmp_path)
    marker = tmp_path / "ran"
    command = _executable(
        tmp_path / "slimdimont-fake",
        f"import pathlib\npathlib.Path({os.fspath(marker)!r}).touch()\n",
    )

    with pytest.raises(ValueError, match="at least 6, got 5"):
        tool(command=os.fspath(command)).discover(
            os.fspath(foreground),
            os.fspath(background),
            os.fspath(tmp_path / "out"),
            1,
            length=5,
        )
    assert not marker.exists()


@pytest.mark.parametrize(
    ("tool", "kwargs", "xml"),
    [
        (DimontDiscoveryTool, {}, _dimont_xml(6)),
        (SlimDiscoveryTool, {}, _slim_xml(6)),
    ],
    ids=["dimont", "slim"],
)
def test_jstacs_adapters_reject_a_model_of_another_length(tmp_path, tool, kwargs, xml):
    foreground, background = _inputs(tmp_path)
    command = _argv_writer(tmp_path, "slimdimont-fake", xml)

    with pytest.raises(ValueError, match="has length 6, expected 8"):
        tool(command=os.fspath(command), **kwargs).discover(
            os.fspath(foreground),
            os.fspath(background),
            os.fspath(tmp_path / "out"),
            1,
            length=8,
        )


@pytest.mark.parametrize(
    ("tool", "xml"),
    [
        (DimontDiscoveryTool, _slim_xml(6)),
        (SlimDiscoveryTool, _dimont_xml(6)),
    ],
    ids=["dimont-reads-slim-xml", "slim-reads-markov-xml"],
)
def test_jstacs_adapters_reject_a_model_of_the_other_kind(tmp_path, tool, xml):
    foreground, background = _inputs(tmp_path)
    command = _argv_writer(tmp_path, "slimdimont-fake", xml)

    with pytest.raises(ModelFormatError):
        tool(command=os.fspath(command)).discover(
            os.fspath(foreground),
            os.fspath(background),
            os.fspath(tmp_path / "out"),
            1,
            length=6,
        )


@pytest.mark.parametrize(
    ("tool", "kwargs", "message"),
    [
        (DimontDiscoveryTool, {"order": -1}, "Dimont order"),
        (DimontDiscoveryTool, {"order": 4}, "Dimont order"),
        (DimontDiscoveryTool, {"order": True}, "Dimont order"),
        (DimontDiscoveryTool, {"order": 1.5}, "Dimont order"),
        (SlimDiscoveryTool, {"distance": 0}, "Slim distance"),
        (SlimDiscoveryTool, {"distance": -5}, "Slim distance"),
        (SlimDiscoveryTool, {"distance": True}, "Slim distance"),
        (DimontDiscoveryTool, {"starts": 0}, "starts"),
        (SlimDiscoveryTool, {"starts": 101}, "starts"),
    ],
)
def test_jstacs_adapters_validate_their_options(tool, kwargs, message):
    with pytest.raises(ValueError, match=message):
        tool(**kwargs)


def test_jstacs_models_are_read_by_model_number(tmp_path):
    # Model 10 follows model 2; other XML files are not models.
    for name in (
        "dimont-model-10.xml",
        "dimont-model-2.xml",
        "dimont-model-1.xml",
        "dimont-pwm-1.xml",
        "dimont-model-0.xml",
        "slim-model-3.xml",
        "other.xml",
    ):
        (tmp_path / name).write_text("<root/>")

    assert [
        os.path.basename(path)
        for path in _jstacs_model_paths(os.fspath(tmp_path), "dimont")
    ] == ["dimont-model-1.xml", "dimont-model-2.xml", "dimont-model-10.xml"]


def test_jstacs_run_without_model_files_is_an_error(tmp_path):
    foreground, background = _inputs(tmp_path)
    command = _executable(
        tmp_path / "slimdimont-fake",
        "import pathlib, sys\n"
        "args = dict(item.split('=', 1) for item in sys.argv[1:] if '=' in item)\n"
        "pathlib.Path(args['home'], 'slim.xml').write_text('<root/>')\n",
    )

    with pytest.raises(FileNotFoundError, match="slim-model-<N>.xml"):
        SlimDiscoveryTool(command=os.fspath(command)).discover(
            os.fspath(foreground),
            os.fspath(background),
            os.fspath(tmp_path / "out"),
            1,
            length=6,
        )


def test_jstacs_adapters_fill_unknown_symbols_and_exclude_sequences_without_any(
    tmp_path, caplog
):
    foreground = tmp_path / "fg.fa"
    foreground.write_text(">p1\nACGTNNNNAC\n>p2\nNNNNNNNNNN\n>p3\nTTGACCATGG\n")
    background = tmp_path / "bg.fa"
    background.write_text(">b1\nNNNNNNNNNN\n>b2\nAAAAANNNNN\n")
    command = _argv_writer(tmp_path, "slimdimont-fake", _slim_xml(6))
    output = tmp_path / "out"

    with caplog.at_level(logging.WARNING, logger="motifhorde.io"):
        SlimDiscoveryTool(command=os.fspath(command)).discover(
            os.fspath(foreground), os.fspath(background), os.fspath(output), 1, length=6
        )

    peaks = (output / "train.annot.fa").read_text().splitlines()
    background_rows = (output / "train.bg.fa").read_text().splitlines()
    assert len(peaks) == 4  # p2 consists of N only and is excluded
    assert peaks[1].startswith("ACGT") and peaks[1].endswith("AC")
    assert peaks[3] == "TTGACCATGG"
    assert background_rows == [">background_0", "AAAAAAAAAA"]
    for row in (peaks[1], peaks[3], background_rows[1]):
        assert set(row) <= set("ACGT")
    warnings = [record.getMessage() for record in caplog.records]
    assert any(
        "1 of 3 peak sequences" in message and "'p2'" in message for message in warnings
    )
    assert any("1 of 2 background sequences" in message for message in warnings)


def test_discovery_rejects_wrong_meme_length(tmp_path):
    foreground, background = _inputs(tmp_path)
    command = _executable(
        tmp_path / "meme-fake",
        "import pathlib, sys\n"
        "root = pathlib.Path(sys.argv[sys.argv.index('-oc') + 1])\n"
        "(root / 'meme.txt').write_text(" + repr(_meme_text("Wrong", length=5)) + ")\n",
    )

    with pytest.raises(ValueError, match="expected 4"):
        MemeDiscoveryTool(
            command=os.fspath(command),
            meme2meme_command=os.fspath(_meme2meme_passthrough(tmp_path)),
        ).discover(
            os.fspath(foreground),
            os.fspath(background),
            os.fspath(tmp_path / "out"),
            1,
            length=4,
        )


def test_meme2meme_failure_is_reported(tmp_path):
    foreground, background = _inputs(tmp_path)
    meme = _executable(
        tmp_path / "meme-fake",
        "import pathlib, sys\n"
        "root = pathlib.Path(sys.argv[sys.argv.index('-oc') + 1])\n"
        "(root / 'meme.txt').write_text(" + repr(_meme_text("Only")) + ")\n",
    )
    converter = _executable(
        tmp_path / "meme2meme-fake",
        "import sys\nprint('conversion error', file=sys.stderr)\nsys.exit(4)\n",
    )
    with pytest.raises(RuntimeError, match="Return code: 4"):
        MemeDiscoveryTool(
            command=os.fspath(meme),
            meme2meme_command=os.fspath(converter),
        ).discover(
            os.fspath(foreground),
            os.fspath(background),
            os.fspath(tmp_path / "out"),
            1,
            length=4,
        )


def test_meme2meme_empty_output_is_an_error(tmp_path):
    foreground, background = _inputs(tmp_path)
    meme = _executable(
        tmp_path / "meme-fake",
        "import pathlib, sys\n"
        "root = pathlib.Path(sys.argv[sys.argv.index('-oc') + 1])\n"
        "(root / 'meme.txt').write_text(" + repr(_meme_text("Only")) + ")\n",
    )
    converter = _executable(tmp_path / "meme2meme-fake", "pass\n")
    with pytest.raises(RuntimeError, match="meme2meme produced no MEME output"):
        MemeDiscoveryTool(
            command=os.fspath(meme),
            meme2meme_command=os.fspath(converter),
        ).discover(
            os.fspath(foreground),
            os.fspath(background),
            os.fspath(tmp_path / "out"),
            1,
            length=4,
        )


def test_run_checked_reports_process_details(tmp_path):
    command = _executable(
        tmp_path / "fail",
        "import sys\nprint('out')\nprint('err', file=sys.stderr)\nsys.exit(3)\n",
    )

    with pytest.raises(RuntimeError, match=r"Return code: 3") as error:
        run_checked([os.fspath(command)])
    assert "out" in str(error.value)
    assert "err" in str(error.value)


def test_resolvers_use_cli_then_environment_then_path(tmp_path, monkeypatch):
    cli = tmp_path / "cli"
    env = tmp_path / "env"
    path = tmp_path / "path"
    for value in (cli, env, path):
        value.touch()
    monkeypatch.setenv("HORDEMOTIFS_TEST_COMMAND", os.fspath(env))
    monkeypatch.setattr("motifhorde.external.shutil.which", lambda _: os.fspath(path))

    assert resolve_command(
        "tool", os.fspath(cli), "HORDEMOTIFS_TEST_COMMAND"
    ) == os.fspath(cli)
    assert resolve_command("tool", env_var="HORDEMOTIFS_TEST_COMMAND") == os.fspath(env)
    monkeypatch.delenv("HORDEMOTIFS_TEST_COMMAND")
    assert resolve_command("tool", env_var="HORDEMOTIFS_TEST_COMMAND") == os.fspath(
        path
    )


def test_jstacs_fasta_and_single_internal_thread(tmp_path):
    source = tmp_path / "input.fa"
    output = tmp_path / "annotated.fa"
    source.write_text(">first description\nACGT\n>second\nTGCA\n")
    write_jstacs_fasta(os.fspath(source), os.fspath(output))
    lines = output.read_text().splitlines()
    # Jstacs ranks sequences by a signal where larger means more confident, so
    # without a signal table the first sequence of the file gets the largest one.
    assert lines[0] == "> position: 2; value: 2"
    assert lines[2] == "> position: 2; value: 1"

    args = _build_jstacs_args(
        "slimdimont",
        "4G",
        "out",
        "train.annot.fa",
        "train.bg.fa",
        "dimont",
        8,
        "position",
        "value",
        -1,
        0,
        4.0,
        20,
        True,
        1,
    )
    assert args[-1] == "threads=1"


def test_run_checked_does_not_use_shell(monkeypatch):
    seen = {}

    def fake_run(args, **kwargs):
        seen.update(kwargs)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr("motifhorde.external.subprocess.run", fake_run)
    run_checked(["echo", "$(touch should-not-run)"])
    assert seen["shell"] is False


def test_meme2meme_blank_line_after_motif_is_compacted(tmp_path):
    foreground, background = _inputs(tmp_path)
    meme = _executable(
        tmp_path / "meme-fake",
        "import pathlib, sys\n"
        "root = pathlib.Path(sys.argv[sys.argv.index('-oc') + 1])\n"
        "(root / 'meme.txt').write_text(" + repr(_meme_text("Only")) + ")\n",
    )
    converter = _executable(
        tmp_path / "meme2meme-fake",
        "import pathlib, sys\n"
        "lines = pathlib.Path(sys.argv[1]).read_text().splitlines()\n"
        "out = []\n"
        "for line in lines:\n"
        "    out.append(line)\n"
        "    if line.startswith('MOTIF'):\n"
        "        out.append('')\n"
        "sys.stdout.write('\\n'.join(out) + '\\n')\n",
    )
    models = MemeDiscoveryTool(
        command=os.fspath(meme),
        meme2meme_command=os.fspath(converter),
    ).discover(
        os.fspath(foreground),
        os.fspath(background),
        os.fspath(tmp_path / "out"),
        1,
        length=4,
    )
    assert [(model.name, model.motif_length) for model in models] == [("Meme-1", 4)]
