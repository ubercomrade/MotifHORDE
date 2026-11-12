# MotifHORDE

MotifHORDE orchestrates de novo motif discovery, odd/even bootstrap
validation, Mimosa profile comparison, and portable result export.

## Requirements

- Python `>=3.12,<3.14`;
- `mimosa-tool>=2.0.0,<2.1`;
- external discovery programs on `PATH` or supplied explicitly.

The conda-first environment installs every discovery program from Bioconda:
MEME Suite (`streme`, `meme`), `bammmotif2` (`BaMMmotif`), and `dimont`
(`slimdimont`, which brings its own OpenJDK):

```bash
conda env create -f environment.yml
conda activate motifhorde
uv sync --locked
```

All discovery programs are external processes. MotifHORDE does not ship their
binaries, JARs, or model artifacts.

## CLI

The four positional arguments are stable:

```text
motifhorde FOREGROUND.fa BACKGROUND.fa PROMOTERS.fa OUTPUT_DIR
```

Supported tools are `streme`, `meme`, `bamm`, `dimont`, and `slim`. 
For example:

```bash
motifhorde peaks.fa background.fa promoters.fa output/ \
  --tool streme --length 8-20-4 --nmotifs 5 \
  --jobs 4
```

`--seed` is accepted but currently has no effect with any enabled tool (only
SiteGA used it).

Motifs are compared with Mimosa's profile comparison (weighted Jaccard over
`-log10(ERR)` profiles, `min_logerr=4`); there is no metric option. All
comparisons run on a fixed set of 10,000 random sequences of length 100
(`motifhorde.comparison.comparison_sequences()`), not on the input FASTA files. Use
`--comparison-criterion p-value` with a Mimosa null-distribution directory
bundle passed to `--mimosa-null-distribution`. The bundle must be built with
the same `search_range` as `--mimosa-search-range` (default 10, Mimosa's own
default is 5), `min_logerr=4`, the default `HybridEmpiricalLogTail`
normalization and `sequences=comparison_sequences()`.

<!-- SITEGA-DISABLED: SiteGA CLI usage
SiteGA uses `--lpd` for the maximum LPD distance (`1..6`) and `--features` for
the feature-count grid:

```bash
motifhorde peaks.fa background.fa promoters.fa output/ \
  --tool sitega --length 10-16-2 --lpd 6 --features 10-40-10 \
  --sitega-command sitega
```
SITEGA-DISABLED-END -->

`--tool dimont` and `--tool slim` train with the same program, `slimdimont` from
the Bioconda `dimont` package, and differ in the motif model. MotifHORDE sets the
sign of SlimDimont's `motifOrder` from the tool you choose:

| Tool | Motif model | Option | `motifOrder` |
| --- | --- | --- | --- |
| `dimont` | PWM or inhomogeneous Markov model | `--dimont-order 0..3` (default 0, a PWM) | the order |
| `slim` | LSlim: each position may depend on one of the preceding positions | `--slim-distance N` (default 5, at least 1) | minus the distance |

`--tool dimont` is therefore SlimDimont with a Markov motif model, not the
separate Dimont program: the seeding, the optimization, and the motif width
differ from it. SlimDimont keeps the requested width, so `--length` is the
model length for both tools; it must be at least 6. `--jstacs-ess` (default 4),
`--jstacs-starts` (1 to 100, default 20), `--jstacs-bg-order`,
`--jstacs-modify`/`--no-jstacs-modify`, and `--java-xmx` (default `4G`) apply to
both tools.

SlimDimont weights sequences by a per-sequence signal: a larger value
means higher confidence that the sequence is bound. Pass the peak table with
`--signal-bed peaks.narrowPeak` to use the real signal. It is read from column 7
(`signalValue`) of `.narrowPeak` and `.broadPeak` files and from column 5
(`score`) of other BED files; `--signal-column` selects another column (for
example 8 for the -log10 p-value). The BED name column (4) must equal the
foreground FASTA names or their part before `::` (the form written by
`bedtools getfasta -name+`), and every FASTA record needs a row. Without
`--signal-bed` the signal decreases along the foreground FASTA, so the file
must be sorted from the strongest peak to the weakest.

The background FASTA is passed to SlimDimont as its own negative input
(`bg=`), not merged into the peaks. Every background sequence has zero weight
for the bound class and a uniform position distribution. The peak weights are
ranked among the peaks only, so the background does not change them. In
bootstrap tasks each half of the peaks is trained with the whole background.

SlimDimont accepts only A, C, G, and T. Any other symbol (`N`, IUPAC codes) in
the peaks or the background is replaced by a random nucleotide drawn with the
nucleotide frequencies of the same sequence; the same sequence is always filled
the same way. A sequence without a single A, C, G, or T is excluded from the
SlimDimont input with a warning. Motif evaluation and comparison use the
original sequences.

Executable resolution is CLI option, environment variable, then `PATH`:

| Tool | CLI option | Environment variable |
| --- | --- | --- |
| MEME | `--meme-command` | `HORDEMOTIFS_MEME_COMMAND` |
| STREME | `--streme-command` | `HORDEMOTIFS_STREME_COMMAND` |
| BaMM | `--bamm-command` | `HORDEMOTIFS_BAMM_COMMAND` |
| SlimDimont (`dimont` and `slim`) | `--slimdimont-command` | `HORDEMOTIFS_SLIMDIMONT_COMMAND` |

The default commands are `streme`, `meme`, `BaMMmotif`, and `slimdimont`.

## Output

Results are written below `OUTPUT_DIR/<tool>`:

```text
bootstrap/
  tasks/task_0000/...
  models/<task-id>
  statistics.json
motifs/
  models/rank_001_<name>
  models/all_motifs_in_pfm_form.meme
  statistics.json
```

Every model is a Mimosa portable directory bundle. `statistics.json` contains
`schema_version`, `tool`, and an ordered `motifs` list. Bootstrap entries have
`id`, `model`, `name`, `split`, `params`, and `metrics`; final entries have
`rank`, `model`, `name`, `params`, and `metrics`. The combined
`all_motifs_in_pfm_form.meme` export reports the real per-motif site count
(`nsites`) reconstructed from the promoters instead of a placeholder.

Existing result bundles are never overwritten. Regenerate old pickle/joblib
outputs from discovery inputs or interoperable MEME data.

<!-- SITEGA-DISABLED: SiteGA manifest section, the table row for
`--sitega-command` / `HORDEMOTIFS_SITEGA_COMMAND` was removed from the
executable table above

## SiteGA manifest

The external SiteGA process receives `--manifest <path>` and writes a versioned
JSON manifest. MotifHORDE validates its schema/status, ordered model list,
relative paths, containment, file existence, `sitega` type, and model length.
It does not infer model order from filenames.
The manifest must include `schema_version: 1`, `status`, `message`, and a
`models` list with `model_file`, `model_type`, `length`, and `name` for every
entry, including entries beyond the requested motif limit.
SITEGA-DISABLED-END -->

## Python API

Use Mimosa directly for model and sequence operations:

```python
from mimosa import BestPerSequence, TopFractionHits, read_fasta, read_model
from mimosa import reconstruct_pfm, scan

sequences, names = read_fasta("peaks.fa")
model = read_model("motif.meme", format="meme")
scores = scan(model, sequences, strands="best")
pfm = reconstruct_pfm(model, sequences, TopFractionHits(0.10, BestPerSequence()))
```

MotifHORDE-specific helpers are limited to external discovery adapters,
evaluation, orchestration, discovery FASTA variants, and combined MEME PFM
export. There is no `GenericModel`, pickle loader, or Tomtom comparator.

See [MIGRATION.md](MIGRATION.md) for removed Python APIs and changes to
comparison, output, and null-bundle contracts.

## Development checks

```bash
uv lock
uv sync --locked
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv build
git diff --check
```
