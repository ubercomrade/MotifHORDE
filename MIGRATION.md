## Mimosa 2.1.0 and train/validation/test workflow

MotifHORDE now requires `mimosa-tool>=2.1.0,<2.2` with the mandatory native Rust
CPU backend (`mimosa._native`). The `cuda` and `rocm` extras and the JAX/GPU
runtime were removed; `JAX_PLATFORMS` and GPU drivers no longer affect
comparison or Monte Carlo. MotifHORDE itself remains pure Python: published
Mimosa wheels need no Rust toolchain, while building `mimosa-tool` from source
requires Rust. `mimosa_version` is still recorded in `statistics.json`; old
result directories remain untouched and are not migrated automatically.

The odd/even bootstrap was replaced by a deterministic group-aware
train/validation/test workflow:

- CLI defaults are a `60/20/20` split, `--seed 127`, `--min-eval-peaks 100`.
  With `--split-mode auto`, batches that cannot supply 100 validation and test
  peaks fall back to repeated group-aware CV (`--cv-repeats 2`,
  `--cv-train-fraction 0.8`) with no separate test; their metrics are marked as
  validation.
- Groups come from overlapping `name::chrom:start-end(strand)` intervals or an
  explicit `--split-groups` table; exact duplicate sequences stay together.
  Foreground and background are split by role together.
- Each grid parameter combination runs one discovery on train. Validation
  candidates are scored on validation against validation background and pass
  a family-wise gate (`--validation-alpha 0.05`, `--null-shuffles 20`) or an
  explicit `--validation-metric-threshold`. Only `--metric` drives selection.
- A shortlist (`--confirmation-top-k 10`) is confirmed on
  `--confirmation-splits 2` splits inside non-test data; confirmed requires
  rediscovery in `--confirmation-min-fraction 1.0` (default both splits).
  Other validation-passing candidates are `exploratory` unless
  `--no-include-exploratory`.
- Selected parameters are refitted on train+validation only; test is evaluated
  once and its metrics never drive selection.
- New output layout is `splits.json` plus `screening/`, `confirmation/` and
  `motifs/`, with `schema_version: 2`. Legacy `bootstrap/` directories are left
  untouched. Tomtom reports are written per stage as `comparisons.jsonl`.
- `--seed` is now effective for splits, null shuffles and confirmation; it is
  still separate from `--mimosa-mc-seed` and tool-specific discovery seeds.
  Internal `Bootstrapper` helpers were replaced by reusable task execution and
  splitting helpers; the four CLI positionals and discovery tool names remain
  unchanged.
- MEME, STREME and BaMM output is converted to compact MEME through the
  external MEME Suite command `meme2meme` before Mimosa reads it. Its executable
  resolves via `--meme2meme-command`, `HORDEMOTIFS_MEME2MEME_COMMAND`, then
  `PATH`, and the MEME conda package already provides it. This handles the full
  verbose MEME 5.5.x `meme.txt` format that `mimosa.read_meme` does not parse.

The default Mimosa Monte Carlo replicate count remains 500 (minimum raw
p-value 1/501). Set `--mimosa-mc-replicates 1000` (or
`mimosa_mc_replicates=1000`) to retain the former 1000-replicate setting.

## Mimosa 2.0.1

Mimosa comparisons now use exact `EmpiricalLogTail` normalization. The removed
`--mimosa-null-distribution` and Python `null_distribution` options are replaced
by `--mimosa-mc-replicates` / `--mimosa-mc-seed` (Python: `mimosa_mc_replicates`
/ `mimosa_mc_seed`). Direct Monte Carlo randomizes the query, so historical
p-values require recomputation; reproduce them with the earlier MotifHORDE and
Mimosa 2.0.0. Existing statistics remain readable. Comparison metadata adds MC
parameters; model and MEME formats are unchanged.

# Comparison and output compatibility

## Optional Tomtom backend

Existing commands keep Mimosa profile comparison and the default score
threshold of 0.9. Four positional arguments, discovery tools and model bundles
are unchanged; task IDs and result directories follow the new
screening/confirmation layout described above. SiteGA stays disabled. No new
Python dependencies or model serialization formats are introduced.

Use `--comparison-backend tomtom` to switch all comparison stages to external
Tomtom. Its default criterion is `p-value` and threshold is 0.05. The selected
value is a BH adjustment of raw Tomtom p-values, not Mimosa's profile score or
Tomtom's q-value. Thresholds and null distributions cannot be transferred
between backends. This is an explicit new adapter, not restoration of the
legacy matrix/Tomtom API or removed metric switches.

In Python, `DeNovoPipeline` now takes `comparison_backend` and `tomtom_command`.
An omitted `comparison_criterion` chooses `score` for Mimosa or `p-value` for
Tomtom. Explicit incompatible parameters raise errors before discovery; a
Tomtom version probe occurs at the start of `run`. Explicit
`mimosa_search_range`, even 10, is incompatible with Tomtom. For Mimosa an
omitted search range still resolves to 10. `ComparisonSettings` likewise
validates backend-specific fields and exposes complete `compare_batch` calls.

Tomtom compares PFM projections rebuilt with public Mimosa site/matrix APIs;
dependency information in BaMM, Dimont and Slim is lost. Projections use the
fixed `comparison_sequences()` set; final exports use promoters. Family
definitions and query directions are documented in [README.md](README.md).
Repartitioning targets changes Tomtom's null model and is not a transparent
performance optimization. Per-query BH adjustment does not establish a global
FDR guarantee for the adaptively selected final motif set.

## Statistics and MEME export

Statistics now use JSON `schema_version: 2` with separate `validation_metrics`
and `test_metrics`, tier/stability/fit metadata, split settings and a
`comparison` object. Legacy schema 1 results under `bootstrap/` remain readable
and untouched. Tomtom writes stage-local `comparisons.jsonl` reports, one
versioned record per batch containing raw statistics, alignments, adjusted
p-values and exact BH-family indices. The report's matrix order maps to its
ordered query and target lists.

The shared MEME writer now normalizes count matrices before writing the
`letter-probability matrix`. It rejects nonpositive site counts and negative
entries. Final export retains the observed site count during Mimosa site
extraction instead of inferring it from a normalized PFM (which yielded 1).
Probabilities use nine decimal places. Selection in the default Mimosa mode
is unchanged; exported `nsites` metadata is corrected.

Existing bundles, statistics and comparison reports are not overwritten.
Run with a new output directory when switching backends. Portable models
still use `mimosa.write_model`; pickle/joblib results must be regenerated from
discovery inputs or interoperable MEME data. Mimosa p-value comparison still
now uses direct Monte Carlo rather than a null-distribution directory bundle.
