## Monte Carlo defaults and GPU

The default Mimosa Monte Carlo replicate count is now 500 instead of 1000.
This raises the smallest raw p-value from 1/1001 to 1/501 and may change BH
selection. Set `--mimosa-mc-replicates 1000` (or `mimosa_mc_replicates=1000`)
to retain the former setting. An installed compatible JAX GPU plugin enables
accelerator execution; the locked default environment remains CPU-only. Use
`uv sync --locked --extra cuda` for NVIDIA or `uv sync --locked --extra rocm`
for AMD with compatible system ROCm 7. Supply the same extra to `uv run`;
the two extras are mutually exclusive.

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
threshold of 0.9. Four positional arguments, discovery tools, bootstrap task
IDs, model bundles and result directories are unchanged. SiteGA stays disabled.
No new Python dependencies or model serialization formats are introduced.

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

Statistics retain JSON `schema_version: 1` with an additive `comparison`
object. Consumers should tolerate this extra top-level field. Tomtom also
writes `motifs/comparisons.jsonl`, one versioned record per batch containing
raw statistics, alignments, adjusted p-values and exact BH-family indices.
The report's matrix order maps to its ordered query and target lists.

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
