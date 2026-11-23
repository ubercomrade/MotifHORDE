from __future__ import annotations

import numpy as np
import pytest
import sys
from mimosa import EncodedSequences, PWM


@pytest.fixture
def fake_tomtom(tmp_path):
    """A real child process with strict inputs and deliberately shuffled rows."""
    command = tmp_path / "fake tomtom"
    log = tmp_path / "tomtom_calls.jsonl"
    command.write_text(
        f"#!{sys.executable}\n"
        + r"""
import json
import re
import sys
from pathlib import Path
"""
        + f"log = Path({str(log)!r})\n"
        + r"""
args = sys.argv[1:]
with log.open('a') as handle:
    handle.write(json.dumps(args) + '\n')
if args == ['-version']:
    print('5.5.9')
    sys.exit(0)
assert args[:8] == ['-dist', 'ed', '-motif-pseudo', '0.1', '-min-overlap', '1', '-thresh', '1']
def motifs(path):
    lines = Path(path).read_text().splitlines()
    output = []
    for i, line in enumerate(lines):
        if line.startswith('MOTIF '):
            width = int(re.search(r'w= (\d+)', lines[i+1])[1])
            nsites = int(re.search(r'nsites= (\d+)', lines[i+1])[1])
            assert nsites > 0
            for row in lines[i+2:i+2+width]:
                assert abs(sum(map(float, row.split())) - 1) < 1e-6
            output.append((line.split()[1], width))
    return output
queries, targets = motifs(args[-2]), motifs(args[-1])
out = Path(args[args.index('-o')+1])
out.mkdir()
header = 'Query_ID\tTarget_ID\tOptimal_offset\tp-value\tE-value\tq-value\tOverlap\tQuery_consensus\tTarget_consensus\tOrientation\n'
rows = [f'{q}\t{t}\t0\t0.001\t{0.001*len(targets)}\t0.9\t{min(qw,tw)}\tACGT\tACGT\t+\n'
        for q,qw in queries for t,tw in targets]
(out/'tomtom.tsv').write_text(header + ''.join(reversed(rows)) + '\n# fake command\n')
"""
    )
    command.chmod(0o755)
    return command, log


@pytest.fixture
def sequences() -> EncodedSequences:
    return EncodedSequences.from_strings(
        ["ACGTACGTACGT", "AAAAACCCCCGG", "GGGGTTTTAAAA", "TACGTACGTACG"]
    )


@pytest.fixture
def pwm_model() -> PWM:
    weights = np.array(
        [
            [3.0, -2.0, -2.0, 3.0],
            [-2.0, 3.0, -2.0, -2.0],
            [-2.0, -2.0, 3.0, -2.0],
            [-2.0, -2.0, -2.0, 3.0],
            [-3.0, -3.0, -3.0, -3.0],
        ],
        dtype=np.float32,
    )
    return PWM("Fixture", weights, (0.25, 0.25, 0.25, 0.25))
