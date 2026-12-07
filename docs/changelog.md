# Changelog

All notable changes to this project will be documented in this file.

## 0.9.1 [07-12-2026]

Maintenance release used for the co-author tutorial review. Scientific defaults and dependencies are unchanged.

- retain the literal x264 epoch filename in the Linux Conda lock without changing the pinned artifact
- preserve serialized clustering-round order through reload, subset refinement and activation
- retain valid zero-adjusted-p rows in native volcano plots
- resolve saved marker groups explicitly and retain every heatmap gene block after reload
- export finite LIANA circos aesthetics for constant edge and node weights
- include outside legends in API figure exports while preserving explicit export overrides
- provide checksum-verified PBMC10k raw/CellBender and Kang GEO preparation helpers, reviewed mappings and the updated Kang tutorial
- resolve refinement subset selections to Cnn display codes

The legacy empty tagged H5AD table limitation, additional input-folder/QC repairs, and remaining installation/presentation follow-up are tracked for 0.9.2. Older outputs keep their original candidate provenance. This release does not claim a fresh full reader replay.

## 0.9.0 [15-10-2026]

Stable release consolidating the workflow changes in 0.9.0rc1 and 0.9.0rc2.

- expose independent `markers`, `de`, `da`, `enrichment` and `ccc` commands, retaining the deprecated `markers-and-de` alias and the saved-object namespace for compatibility
- add replicate-level activity scoring and covariate-adjusted contrasts through `enrichment sample`
- retain the audited BISC selection, transcriptomic compaction veto, round persistence, refinement and merge-back workflow
- harden sample-feature reconciliation and raw/CellBender count preservation, and support CellBender-only inputs
- preserve the tested platform-specific scientific stacks and include environment definitions, Python constraints and installation instructions in source distributions
- cache and verify NicheNet model downloads, retain R stdout/stderr for diagnosis, and harden BioMart annotation retrieval
- add an explicit Linux x86-64 lock for the 688 tested Conda artifacts, a companion SHA256 manifest and a separate pip requirements file synchronized with the Linux YAML; include these installation inputs in source distributions
- remove automatic MEBOCOST/NicheNet package installation and MEBOCOST Git-resource downloads during analysis; retain the legacy flags as non-installing compatibility options, with explicit missing-backend errors and separate provisioning instructions

## 0.9.0rc2 [01-10-2026]

Second release candidate; not the final 0.9.0 release.

- preserve gene IDs, feature types and genome annotations across sample-specific gene filtering in `load-and-filter`; reconcile nonmissing feature identities before union padding and reject conflicting identities without changing counts, filtering or sample-specific QC statistics
- refresh Kang tutorial DE evidence and provide reproducible input staging and reviewed, state-preserving and broad-identity annotation commands
- validate the fresh Kang pipeline through filtering, integration, clustering, markers, annotation, DE, sample enrichment, DA and LIANA, with count preservation and saved-object checks; statistical support exclusions and fit warnings remain explicit

## 0.9.0rc1 [25-09-2026]

Release candidate for the integrated analysis workflow. This prerelease freezes
the implementation for final release testing; it is not the final 0.9.0 release.

- added the `scomnom enrichment sample` command for replicate-population count pseudobulks, covariate-adjusted HC3 activity contrasts, standardized effects, BH FDR, audited exclusions, separate round-native output, and sample/effect/QC figures with regeneration from stored tables; frozen Kang validation and controls are complete
- corrected pseudobulk DE provenance so exported design formulas match the fitted DESeq2 terms, and documented paired designs using distinct sample-level aggregation and subject covariates
- corrected PyDESeq2 LFC shrinkage by explicitly setting the requested contrast reference, passing the fitted coefficient required by current PyDESeq2, recording per-contrast shrinkage provenance, and failing closed when requested shrinkage cannot be applied
- promoted markers, within-cluster DE, differential abundance, enrichment, and CCC to independent top-level CLI routes (`scomnom markers`, `scomnom de`, `scomnom da`, `scomnom enrichment ...`, and `scomnom ccc ...`); the hidden `scomnom markers-and-de ...` route remains as a deprecated compatibility alias for one release
- fixed `scomnom enrichment de` discovery of pseudobulk CSV files in the nested directory layout emitted by `scomnom de`; duplicate exports for the same condition, contrast, and cluster now fail closed
- retained the serialized `adata.uns["markers_and_de"]` schema unchanged so existing AnnData objects and downstream readers remain compatible
- exposed enrichment notebook helpers through `scomnom.enrichment`, with `scomnom.markers_and_de` retained as a compatibility alias
- hardened focused LIANA rescoring by separating sample and subject identifiers, adding explicit independent Mann-Whitney and complete-pair Wilcoxon designs, preserving arbitrary condition/context columns, and rejecting ambiguous repeated-measures layouts
- changed focused LIANA complex handling to require every ligand and receptor subunit; incomplete complexes are retained as explicitly unscored rows rather than being evaluated from partial complexes
- corrected focused LIANA effect plots so significance outlines encode FDR rather than unadjusted p-values, and separated the route-support legend from the effect-size color scale
- hardened automatic scIB embedding selection with a required aggregate improvement over `Unintegrated` while preserving the Pareto-aware biology-and-batch tier hierarchy; selection tiers, deltas, tolerance, and the complete decision table are now persisted
- Hardened cluster compaction with a required one-sided transcriptomic state-divergence veto, strict activity validation, frozen CellTypist eligibility gates, immutable activity floors, deterministic all-pairs grouping, explicit no-op rounds, and native audit tables and review plots. The default veto blocks pairs when more than 2% of eligible nontechnical genes have both absolute log2 fold change at least 1.0 and detection-fraction difference at least 0.20. The transcriptomic view requires assay-aware count pseudobulks and records complete provenance. Obsolete non-gating Pearson diagnostics and their configuration options were removed. Renamed the remaining former `thr_*` controls as adaptive threshold caps while retaining compatibility aliases.
- Added `load-and-filter --skip-doublet-detection` for documented upstream-curated inputs, with explicit skip provenance and no synthetic doublet rate or scores.
- added typed DataFrame sidecars for Zarr and H5AD round-trips, including nullable Booleans and legacy Boolean-string recovery
- corrected CellTypist confidence entropy to operate on row-normalized logistic scores while retaining the raw score margin
- changed pooled and paired LIANA defaults to library-normalized log1p expression, made explicit missing-layer and missing-raw requests fail closed, added route-family provenance, and aligned the pooled settings filename with the documented `liana_settings.tsv` contract
- added confidence coverage and strict-majority purity gates with a stored per-cluster CellTypist label audit
- replaced raw-score decoupler averaging with decoupler's signed per-method z-score consensus, restored `wsum` through WAGGR, propagated target-count filters, and stored method provenance
- changed the effective routine Milo neighbourhood defaults to the validated balanced M05 setting: 1,000 initial vertices, 75 graph neighbours, and minimum neighbourhood size 50
- retained `custom` as the default Milo scale label so direct numeric overrides remain backward-compatible; the named `local`, `balanced`, and `broad` presets remain available
- retained minimum nonzero sample support of three and the existing default Milo region-grouping rule
- preserved canonical reference/test levels and pair identifiers in GLM composition outputs so GLM, CLR, Milo, and scCODA rows join correctly in consensus summaries

## 0.7.1 [16-06-2026]
Load-and-filter QC refinement release:
- added optional fixed lower-count filtering via `--min-counts`
- added automatic per-sample lower-count filtering on `total_counts` using a lower MAD rule, with an optional lower quantile component for stricter datasets
- set default automatic lower-count behavior to:
  - `--min-counts-mad 5.0`
  - `--min-counts-quantile none`
  - activation gate `--min-counts-auto-activate-quantile 0.01`
  - activation floor `--min-counts-auto-activate-below 1000`
- kept fixed `--min-counts` and lower quantile filtering off by default, so the pipeline now applies conservative automatic lower-tail cleanup for ordinary datasets while leaving stronger intervention to explicit user choice
- added prefilter QC diagnostics for the lower-count rule:
  - per-sample cutoff overlays on the `total_counts` violins
  - per-sample summary of the fraction of cells below the lower-count cutoff
- expanded README/manual documentation for the new lower-count QC parameters, defaults, disable patterns, and intended policy

## 0.1.0: [dec 2025]
Implemented a working version of the load-and-filter and integrate modules.

## 0.1.1 [jan 2026]
Minor bug fixes

## 0.1.2 [13-01-2026]
Added 'versioning' to figure folders. Pipeline now doesnt overwrite previous output but keeps sequential '.roundN' folders containing figures per module. Also updated slurm example scripts to enable this.

## 0.1.3 [19-01-2026]
Added first stable version of the cluster-and-annotate module. It is now usable, but still under active development so subject to changes.
### Bug fixes
#### Gene annotation padding bug (mt / QC flags):
Fixed an issue during sample merging where boolean adata.var columns (e.g. mt, ribo, hb) could be upcast to float due to missing values introduced when padding to the union gene set, causing Zarr write failures in some environments.
#### Nullable string categories write failure:
Resolved a crash when writing padded Zarr files caused by pandas nullable string dtypes (e.g. StringArray / ArrowStringArray) in adata.var categorical columns (notably gene_ids), by coercing to storage-safe string representations compatible with older anndata versions.

## 0.1.4 [20-01-2026]
Improved layout of reports.

## 0.1.5 [20-01-2026]
Optimised resolution sweep by removing full ARI table computation. Only adjacent ARIs are needed.
Fixed bug preventing color values to be read from adata.

## 0.1.6 [23-1-2026]
Fixed bug causing violin labels to be drawn horizontal.

## 0.1.7 [27-1-2026]
Fixed bug were cluster-and-annotate was using raw counts instead of cellbender counts.

## 0.1.8 [29-01-2026]
Added first working version of marker calling in the DE module. Module is still under construction, do not use yet.

## 0.1.9 [29-01-2026]
Bug-fix integrate --annotated-run was trying to pick a new best embedding instead of just plotting the annotated scANVI UMAP.

## 0.1.10 [30-01-2026]
Changed reporting behaviour. It now saves a report per round and for each format.

## 0.1.11 [05-02-2026]
Fixed some cluster-and-annotate plots. DE module is now feature complete, but still in testing phase.

## 0.2.0 [06-03-2026]
DE and DA modules are now finished and operational. Changed file output format to compressed and archived *.zarr.tar.zst format. This prevents inode exhaustion. Archives are auto detected at load. Implemented subsetting in the new adata-ops module. Subsetted modules can be reclustered by feeding them to cluster-and-annotate, which has been updated to always recalculate PCs and HVGs to mathc the subsetted data. Added manual cluster renaming support, later moved to `adata-ops rename` in 0.3.1. Added plot-only modes to markers-and-de allowing to refresh plots (eg with the newly renamed idents) without redoing all the computations.

## 0.2.1 [10-03-2026]
Added API epxosure for plotting functions. Also added example notebooks for API usage. Changed plotting engine so that plots create plotArtifactgs, which th ecaller can choose to plot or save to disk. this separates output generation from the plottin gfuciotns and enbale API versus CLI usage of the same functions.

## 0.3.0 [30-03-2026]
Extended adata-ops with annotation-merge, allowing refined subset annotations to be written back into a parent object as a new subset_annotation round or merged into an existing one. Standardized shallow round creation across rename, compaction, projection, and annotation-merge. Added merge-annotation UMAP and cluster QC plots. Split environment files by platform/architecture, fixed an out-of-memory issue in save_dataset, and fixed cluster ordering in violin plots.

## 0.3.1 [31-03-2026]
Moved manual renaming from cluster-and-annotate into adata-ops as `adata-ops rename`, so subset refinement now lives fully under adata-ops. Fixed rename logging and summaries so they report the correct parent round id.

## 0.3.2 [02-04-2026]
Added an option to rename to collapse same name clusters into broader categories.

## 0.3.3 [08-04-2026]
Made markers-and-de outputs round-aware in both result folder names and default AnnData output names, so concurrent runs on different rounds no longer collide. Also removed redundant nested DE/DA/markers directory layers inside those round-namespaced output folders.

## 0.4.0 [13-04-2026]
Added `markers-and-de enrichment` as a dedicated command group with:
- `enrichment cluster` for round-native enrichment on AnnData rounds (including condition-aware grouping syntax such as `sex:MASLD`)
- `enrichment de` for enrichment directly from exported DE tables without loading AnnData
- `enrichment module-score` for custom module scoring with Scanpy backend plus an AUCell backend option

Added gene prefiltering support via `--gene-filter` across enrichment and DE execution paths (separate from plot-only `--plot-gene-filter`), with strict failure behavior for invalid filters and improved gene-annotation handling for filters based on `gene_type`, `gene_chrom`, and `gene_id`.

Extended public API exposure for enrichment and module-score workflows and added notebook-facing plotting support for decoupler outputs.

Improved save robustness and memory behavior around Zarr serialization by:
- introducing sidecar storage for complex/large `uns` payloads with automatic rehydration on load
- hardening object-dtype handling for sidecar payloads and Zarr metadata coercion
- adding save-stage memory checkpoints in `save_dataset` to make HPC OOM diagnostics explicit
- applying DE uns-pruning before enrichment save to reduce carried memory footprint

## 0.4.1 [13-04-2026]
Documentation and release housekeeping update:
- added README section for `adata-ops annotation-merge` (subset back-merge workflow, key flags, and examples)
- corrected changelog ordering for the `0.3.2` / `0.3.3` entries

## 0.5.0 [28-04-2026]
Stability and robustness release focused on DE execution and dataset serialization:
- fixed within-cluster DE gene-filter indexing mismatch that could crash conditional runs with `IndexError` when filtered gene sets were used
- added `--target-groups` support for within-cluster DE so users can restrict analysis to selected populations
- capped and unified DE worker control via `--max-workers` for both pseudobulk and cell-level phases to reduce native-thread instability on large HPC runs
- improved DE report run-folder detection to support round-aware directory names like `de_<round_id>_roundN` (case-insensitive and backward-compatible)

Serialization and save-path hardening:
- hardened sidecar writing for nested object dtypes (including structured arrays with object fields) to avoid Zarr object-dtype resolution failures
- made sidecar payload failures non-fatal during save so core dataset writes still complete, with warning-level diagnostics for skipped payloads
- reduced `save_dataset` log noise by moving memory checkpoint and per-payload sidecar write lines to debug-level output

Documentation and CLI ergonomics:
- documented a practical fallback strategy for large DE workloads: split `--run both` into separate `--run pseudobulk` and `--run cell` jobs when needed
- added CLI support to force CellTypist recomputation with explicit reuse/refresh control

## 0.6.0 [30-04-2026]
HPC workflow standardization release:
- DE execution stability fix: hardened within-cluster pseudobulk scheduling and thread behavior for HPC runs, preventing recurrent segfault/oversubscription patterns seen in large multi-contrast jobs; documented recommended worker/thread settings in the SLURM examples
- added a generic SLURM template (`slurm/scomnom_template.job`) with configurable command slot, scratch staging, figure-tree carry-over, strict shell safety (`set -euo pipefail`), and BLAS/OpenMP oversubscription guards (`OMP/MKL/OPENBLAS/NUMEXPR/VECLIB/IGRAPH` set to 1)
- added numbered module SLURM examples covering the main pipeline and optional subset branch:
  - `scomnom_1_load_and_filter.job`
  - `scomnom_2_integrate.job`
  - `scomnom_3_cluster_and_annotate.job`
  - `scomnom_4_markers.job`
  - `scomnom_5_integrate_annotated_run.job`
  - `scomnom_5a_subset.job`
  - `scomnom_5b_annotation_merge.job`
  - `scomnom_6_rename.job`
  - `scomnom_6a_rename_archetypes.job`
  - `scomnom_7_de.job`
  - `scomnom_8_da.job`
  - `scomnom_9_enrichment_cluster.job`
- removed legacy unnumbered SLURM examples to avoid duplication and drift
- updated README workflow documentation to reflect the optional subset/merge branch and the expanded numbered SLURM examples list

## 0.6.1 [05-05-2026]
Post-0.6.0 SLURM and workflow ordering patch:
- fixed strict-shell activation in all SLURM templates/examples by guarding `micromamba activate` with `set +u` / `set -u`, preventing `MKL_INTERFACE_LAYER: unbound variable` failures under `set -u`
- reordered and renumbered the documented SLURM workflow to place marker calling before rename/subset decisions, and shifted downstream step numbering accordingly
- updated README workflow and SLURM script listings to match the new numbering and optional branch labels
- kept changelog ordering chronological (oldest -> newest top-to-bottom)

## 0.7.0 [12-05-2026]
DE enrichment expansion release:
- added MSigDB GSEA support to `markers-and-de de` alongside the existing decoupler-based enrichment path, using the same DE-ranked input signal and storing dedicated `msigdb_gsea` results plus joint concordance summaries
- added concordance-aware MSigDB joint summaries that combine decoupler scores with GSEA direction/significance without collapsing them into a fake combined p-value
- extended `markers-and-de de` CLI and Python API/config surfaces with explicit GSEA and joint-enrichment controls

Plotting and reporting updates:
- added dedicated DE-enrichment plots for MSigDB GSEA and joint concordance, emitted through the native `PlotArtifact` pipeline
- split GSEA and joint figures by cluster and selected MSigDB family, matching the decoupler output rhythm while respecting dynamic CLI-selected gene set collections
- improved enrichment dotplot layout, legend spacing, and color normalization, including safeguards so `-log10(adjusted p-value)` colorbars never display impossible negative ranges
- updated reports, README/API docs, and notebooks to cover the new DE GSEA workflow and outputs

## 0.8.0 [12-05-2026]
AnnData merge operations release:
- added `adata-ops merge` for full multi-input AnnData merging with repeatable `-i/--input-path`, configurable feature join (`--join outer|inner`), and default embedding refresh (`PCA -> neighbors -> UMAP`) after merge
- added strict subset merge mode (`--subset-merge`) with dataset-scoped cluster token resolution (cluster id, exact label, or `Cnn` token extraction), including hard-fail validation for unknown dataset names and ambiguous matches
- added support for per-input short dataset labels via `--dataset-short-label` (fallback `dataset1..N`) and propagated these labels into merge plots and merged metadata columns

OOM/stability and provenance hardening:
- switched merge concatenation to sequential incremental concat with immediate subset release (`gc.collect`) to reduce peak memory versus collect-all concat
- added merged-source metadata columns in `obs`: `merge_source_dataset`, `merge_source_dataset_short`, `merge_source_cluster_id`, `merge_source_cluster_label`, `merge_source_cluster_composite`
- added merged cluster relabeling/renumbering by size to `merge_cluster_id` and `merge_cluster_label`
- hardened `uns["merge"]` persistence by storing structured provenance tables (`inputs_table`, `dataset_summary_table`, `subset_selections_table`) to avoid object-dtype/list rehydration drift after save/load

API and docs:
- exposed merge API wrapper as `scomnom.adata_ops.merge_datasets(...)`
- updated API reference and README merge section with subset TSV format, short-label usage, and emitted metadata/diagnostics

## 0.8.1 [02-06-2026]
Cell-cell communication expansion and documentation cleanup release:
- extended `markers-and-de ccc liana` with cross-tissue sender/receiver filtering via `--dataset-key`, `--source-level`, and `--target-level`
- added LIANA `--signal-scope secreted` filtering backed by CellChatDB route annotations
- added LIANA `--input-mode lognorm`, which builds and reuses cached `lognorm_counts_cb` / `lognorm_counts_raw` layers from preferred count assays
- added donor/sample-level focused LIANA rescoring through `markers-and-de ccc liana-paired`, including candidate LR table normalization, sender/receiver support filters, route-level summaries, missingness tables, group-effect tables, and paired effect plots

New CCC backends:
- added sender-focused NicheNet support through `markers-and-de ccc nichenet`, with receiver-cluster batching, optional gene-list input, receiver-DE-derived gene sets, sender/receiver expressed-gene filtering, cross-tissue restrictions, and an R helper script packaged with scOmnom
- added MEBOCOST support through `markers-and-de ccc mebocost`, including condition expansion, cross-tissue sender/receiver filtering, optional log-normalized input layers, HMDB/sensor annotation handling, summary tables, and baseline plots
- added donor/sample-level focused MEBOCOST rescoring through `markers-and-de ccc mebocost-paired`, with candidate event normalization, event/route scores, missingness outputs, group-effect tables, and paired route plots
- added local dependency bootstrap/cache handling for NicheNet R dependencies and MEBOCOST resources

Plotting and ergonomics:
- improved UMAP marker defaults for large datasets by applying shared point-size, alpha, rasterization, and no-edge styling across cluster and DE UMAP plotting paths
- improved on-data UMAP label readability with bold black labels on translucent white backgrounds
- added CCC comparison/condition-split plots for LIANA and MEBOCOST route, source-target, and paired-effect summaries

Packaging, environments, tests, and docs:
- added R runtime dependencies for NicheNet to the Linux and macOS environment files
- added MEBOCOST installation from GitHub to the environment files
- included packaged R resources in `pyproject.toml`
- expanded CLI/config and analysis tests for the new CCC modes, log-normalized input paths, cross-tissue filtering, paired rescoring, candidate normalization, and plotting behavior
- split the repository documentation into a concise root `README.md` and a full workflow manual at `docs/manual.md`
- fixed the README filename casing so the package `readme = "README.md"` path resolves on case-sensitive systems

## 0.8.2 [03-06-2026]
Cluster-and-annotate CellTypist model selection fix:
- normalized `--celltypist-model None` and related null-like values so CellTypist can be cleanly disabled from the CLI
- made cached CellTypist reuse model-aware, so stored predictions are only reused when they were generated with the same requested model
- added model metadata to stored CellTypist outputs and recompute-on-mismatch behavior to prevent stale immune-model predictions from leaking into later clustering runs
- added focused CLI/runtime tests covering disabled CellTypist mode and recomputation when the requested model changes
