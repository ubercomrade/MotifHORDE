# MotifHORDE

MotifHORDE orchestrates de novo motif discovery with group-aware
train/validation/test selection, motif comparison with Mimosa or optional
Tomtom, and portable result export.

## Requirements

- Python `>=3.12,<3.14`;
- `mimosa-tool>=2.1.0,<2.2` with the mandatory native Rust CPU backend
  (`mimosa._native`);
- external discovery programs on `PATH` or supplied explicitly.

The conda-first environment installs every discovery program from Bioconda:
MEME Suite (`streme`, `meme`), `bammmotif2` (`BaMMmotif`), and `dimont`
(`slimdimont`, which brings its own OpenJDK):

```bash
conda env create -f environment.yml
conda activate motifhorde
uv sync --locked
```

MotifHORDE remains a pure-Python package. Installing a published
`mimosa-tool` wheel does not require a Rust toolchain; building Mimosa from
source requires Rust. All discovery programs are external processes.
MotifHORDE does not ship their binaries, JARs, or model artifacts.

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

`--seed` (default `127`) controls the deterministic group-aware data splits,
null shuffles and confirmation splits. It does not set the internal random
seed of an external discovery tool; use the tool-specific option such as
`--meme-seed` for that.

By default, motifs are compared with Mimosa's profile comparison (weighted Jaccard over
`-log10(ERR)` profiles, `min_logerr=4`); there is no metric option. All
comparisons run on a fixed set of 10,000 random sequences of length 100
(`motifhorde.comparison.comparison_sequences()`), not on the input FASTA files. Use `--comparison-criterion p-value --mimosa-mc-replicates 500
--mimosa-mc-seed 127` for direct Monte Carlo comparison. Mimosa randomizes the
query against fixed targets; raw p-values use `(exceedances + 1) / (replicates + 1)`
and selection uses per-query Benjamini–Hochberg correction. The default search
range is 10, `min_logerr=4`, and normalization is `EmpiricalLogTail`. The MC
seed is independent of split `--seed`. `--jobs` controls screening and
confirmation discovery tasks. The default is 500 replicates and the minimum raw
p-value is 1/501. For a single minimum p-value, BH at 0.05 can retain it in a
family of up to 25 targets; with more targets the outcome also depends on the
other p-values. Increase `--mimosa-mc-replicates` for finer resolution at a
computational cost.

Mimosa uses a native Rust CPU extension for scanning, comparison and Monte
Carlo. There are no JAX or GPU extras; GPU accelerators and `JAX_PLATFORMS` are
not used. The default environment is CPU-only.

## Data split and validation workflow

Discovery parameters are evaluated on a deterministic group-aware
train/validation/test split (default `60/20/20`). Groups are parsed from
`name::chrom:start-end(strand)` coordinates in FASTA names and merged when
intervals overlap; `--split-groups NAME<TAB>GROUP` overrides them. Exact
duplicate sequences are kept in the same group. If either validation or test
has fewer than `--min-eval-peaks` (default 100) peaks, or the batch is smaller
than 500 peaks, `--split-mode auto` switches to repeated group-aware CV
(default 2 repeats, train fraction 0.8) with no separate test and validation
metrics marked as such. Both foreground and background are split by role.

For each parameter combination there is one discovery run on the train split.
Each candidate is evaluated on validation against validation background. A
family-wise validation gate uses the null-max distribution from
composition-preserving shuffled validation peaks (`--validation-alpha 0.05`,
`--null-shuffles 20`) unless `--validation-metric-threshold` is given
explicitly. Only the selected `--metric` drives the gate and ranking; other
metrics are recorded.

Validation-passing motifs are deduplicated through the comparison backend.
The top `--confirmation-top-k` (default 10) are checked on `--confirmation-splits`
(default 2) alternative splits inside non-test data. A motif is `confirmed`
when it is rediscovered in the required fraction (`--confirmation-min-fraction`,
default 1.0); other validation-passing candidates are included as
`exploratory` unless `--no-include-exploratory` is used. Selected parameters
are refitted on train+validation only. Final models are evaluated once on the
held-out test split; test metrics never drive selection.

### Optional Tomtom comparison

Use external [Tomtom from MEME Suite](https://meme-suite.org/meme/doc/tomtom.html)
instead of profile comparison at every selection stage:

```bash
motifhorde peaks.fa background.fa promoters.fa output/ \
  --tool streme --comparison-backend tomtom --comparison-threshold 0.05
```

Tomtom comes with the Bioconda `meme` package already listed in
`environment.yml`. The default command is `tomtom`; override it with
`--tomtom-command` or `HORDEMOTIFS_TOMTOM_COMMAND`. It is required only when
this backend is selected and its version is checked before discovery.

Tomtom compares PFM projections, reconstructed through Mimosa on the same
fixed random sequence set used for profile comparison. Each model contributes
the best site per sequence, restricted to the top 10% of sequences, with the
best strand and Mimosa's PFM pseudocount of 0.25 per nucleotide. The MEME input
contains normalized probabilities and the actual number of selected sites.
BaMM, Dimont and Slim projections lose dependencies between positions; this
mode therefore measures a different kind of similarity from Mimosa profiles.
The final combined MEME export continues to use promoters, independently of
the comparison backend.

The initial Tomtom contract fixes `-dist ed`, `-motif-pseudo 0.1`, both strands,
complete scores, and minimum overlap 1. There is no metric switch. The
comparison criterion defaults to `p-value`, meaning **BH-adjusted raw Tomtom
p-value**, with a default threshold of 0.05. This threshold is a starting
setting, not a biological calibration. Tomtom's own q-values are diagnostic
and do not drive selection. `score`, Mimosa Monte Carlo options, and
`--mimosa-search-range` are rejected with this backend.

Directed comparisons use complete batches. The target set affects Tomtom's
null model, so splitting it into smaller independent runs changes the method.
BH adjustment uses `mimosa.adjusted_pvalues` with these fixed families:

| Stage | Query and targets | BH family per query |
| --- | --- | --- |
| Validation and final redundancy removal | Items in descending validation quality against the complete same set | All earlier items, before greedy decisions; self-pairs excluded |
| Confirmation | Shortlist query against all motifs discovered in one confirmation split for its parameter group | All discovered targets in that split |
| Final refit assignment | Refit-model query against all selected target candidates for its parameter group | All selected targets for that group, before assigning any models |

Greedy redundancy removal still checks similarity only against already kept
items, using adjustments computed over the fixed family. Assignment is a
one-to-one greedy match ordered by validation quality with a fallback to the
validated candidate model when no refit model is similar. Malformed or
incomplete Tomtom output is an error, not an empty match set.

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
ranked among the peaks only, so the background does not change them. Each
screening and confirmation task trains on the train portion of both foreground
and background.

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
| `meme2meme` (MEME/STREME/BaMM output conversion) | `--meme2meme-command` | `HORDEMOTIFS_MEME2MEME_COMMAND` |
| BaMM | `--bamm-command` | `HORDEMOTIFS_BAMM_COMMAND` |
| SlimDimont (`dimont` and `slim`) | `--slimdimont-command` | `HORDEMOTIFS_SLIMDIMONT_COMMAND` |
| Tomtom (optional comparison) | `--tomtom-command` | `HORDEMOTIFS_TOMTOM_COMMAND` |

The default commands are `streme`, `meme`, `meme2meme`, `BaMMmotif`, and
`slimdimont`. MEME/STREME output is normalized to compact MEME with the
external `meme2meme` command from the MEME Suite before Mimosa reads the
models; this keeps full MEME 5.5.x text output usable without duplicating a
parser in MotifHORDE.

## Output

Results are written below `OUTPUT_DIR/<tool>`:

```text
splits.json
screening/
  tasks/task_0000/...
  models/<candidate-id>
  statistics.json
  comparisons.jsonl  # Tomtom only
confirmation/
  tasks/task_0000/...
  models/<candidate-id>
  statistics.json
  comparisons.jsonl  # Tomtom only
motifs/
  models/rank_001_<name>
  models/all_motifs_in_pfm_form.meme
  statistics.json
  comparisons.jsonl  # Tomtom only
```

`statistics.json` files use `schema_version: 2` and include `stage`, `tool`,
an ordered `motifs` list, and `comparison` metadata with backend, criterion,
threshold and comparison-sequence fingerprint. Tomtom adds version, command,
options, projection and BH-family contract. Screening entries record
`validation_metrics`, `gate_pass`, `gate_reason` and `gate_threshold`;
confirmation entries record `stability`, `splits_checked` and `splits_matched`;
final entries record `tier` (`confirmed` or `exploratory`), `stability`,
`fit_source` (`refit` or `fallback`), `validation_metrics` and `test_metrics`
(null in CV fallback). `splits.json` records the split settings, role
indices/names and sequence fingerprints. The combined
`all_motifs_in_pfm_form.meme` export reports the real per-motif site count
(`nsites`) reconstructed from promoters instead of a placeholder.

For Tomtom, each stage directory gets its own `comparisons.jsonl` report of
versioned JSON objects per batch, including ordered query/target identities,
target indices in each BH family and every raw p/E/q-value, adjusted p-value,
offset, overlap and orientation. Results use query-major then target-major
order; positional indices distinguish duplicate names. Pairs outside a BH
family have a null adjusted p-value. Existing reports are protected from
overwrite with the other result files. The report can grow quadratically with
batch size.

Existing result bundles are never overwritten. Legacy results under
`bootstrap/` are left untouched and new runs use the layout above. Regenerate
old pickle/joblib outputs from discovery inputs or interoperable MEME data.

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
group-aware data splits, evaluation, orchestration, discovery FASTA variants,
and combined MEME PFM export. There is no `GenericModel` or pickle loader.
Use `SplitSettings` and the validation/confirmation keyword arguments on
`DeNovoPipeline` for the Python API. Select Tomtom in the pipeline with
`DeNovoPipeline(..., comparison_backend="tomtom",
tomtom_command="/path/to/tomtom")`; omit `comparison_criterion` to select the
backend's default. Mimosa remains responsible for models and evaluation.

See [MIGRATION.md](MIGRATION.md) for removed Python APIs and changes to
comparison and output contracts.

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

Real Tomtom checks are opt-in:

```bash
MOTIFHORDE_RUN_TOMTOM=1 uv run pytest tests/test_tomtom.py
```

Set `HORDEMOTIFS_TOMTOM_COMMAND` when it is not on `PATH`. Fake-process and
selection regression tests run in the normal suite.
