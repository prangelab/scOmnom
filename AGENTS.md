# scOmnom project-wide agent instructions

These rules are persistent for all threads and apply across the whole project.

## Maintenance release preparation

- Preserve immutable v0.9.0 tags, artifacts and historical evidence.
- Version 0.9.1 is the Python 3.11 co-author tutorial-review package. Version 0.9.2 is the manuscript-submission target after review. Dependencies and scientific defaults remain unchanged.
- The user publishes releases manually. Agents may prepare and validate source, distributions, checksums and release notes. Do not publish, create/push release tags, merge release changes or seek publishing credentials.
- Keep development, Python migration and spatial features outside this maintenance package.

## Data IO (mandatory)
- All dataset loading must go through `load_dataset()` in `src/scomnom/io_utils.py`.
- All dataset saving must go through `save_dataset()` in `src/scomnom/io_utils.py`.
- Do not call `adata.write_zarr`, `adata.write_h5ad`, `ad.read_zarr`, or `ad.read_h5ad` directly in new or modified code.
- For CLI/pipeline entry points with optional `output_dir`, the default output location should be `results/`.
- When the input already lives inside a `results/` tree, prefer reusing the nearest `results/` ancestor instead of writing beside nested tables/files.
- Temporary compatibility note: `load_dataset()` currently includes a legacy `_rehydrate` compatibility section to recover historically corrupted/stringified tagged payloads in `adata.uns` (notably old palette payloads).
- Once legacy affected datasets have been re-saved with the fixed serializer, remove that compatibility branch from `_rehydrate` to keep the loader minimal.

## Assay / Layer Conventions (mandatory)
- Treat `counts_cb` as the preferred primary count assay when present. This is the CellBender-denoised count matrix and is the intended default for downstream count-based modeling.
- Treat `counts_raw` as the aligned raw 10x count matrix for the same cells. Use it as the fallback count assay when `counts_cb` is absent, or when explicitly comparing raw vs CellBender behavior.
- Do not assume `adata.raw` is initialized or authoritative for count-based workflows.
- Do not assume `adata.X` still contains counts in downstream objects. `adata.X` may have been normalized/log-transformed later in the pipeline.
- For new count-based methods that need an automatic matrix choice, prefer this order unless a module has a documented reason not to:
  - `adata.layers["counts_cb"]`
  - `adata.layers["counts_raw"]`
  - `adata.X` as a last fallback

## Plot Saving (mandatory)
- Plot functions should emit `PlotArtifact` objects (from `src/scomnom/plot_utils.py`) and must not do direct filesystem saving themselves.
- `PlotArtifact` contains:
  - `stem`: output stem
  - `figdir`: target figure directory
  - `fig`: matplotlib figure handle
  - `savefig_kwargs`: optional kwargs for save behavior
- For CLI/pipeline code paths:
  - Collect artifacts (for example via `@collect_plot_artifacts` / `record_plot_artifact(...)`).
  - Persist them from orchestrator call sites using `persist_plot_artifacts(...)` (which routes to `save_multi(...)`).
  - This keeps file-format/path routing centralized and consistent.
- For API/notebook code paths (`src/scomnom/plotting_api_utils.py`):
  - Do not use CLI routing (`save_multi`) for user-facing file output.
  - Wrappers should display figures and only save when explicit `file=...` is provided.

## API Surface (mandatory)
- Public API must be exposed only via:
  - `src/scomnom/__init__.py`
  - `src/scomnom/plotting.py`
  - `src/scomnom/adata_public.py`
- Do not treat internal module functions as public unless explicitly exported in the files above.

## Plot Parameters (mandatory)
- New plotting parameters must default to current behavior.
- Adding parameters must not change existing CLI behavior unless explicitly requested.

## Plot Architecture (mandatory)
- Underlying plotting functions should construct/return artifacts, not perform direct persistence.
- Orchestrators/pipeline call sites are responsible for artifact persistence.
- API wrappers are responsible for notebook display behavior and optional explicit file saving.

## Public Signatures (mandatory)
- Do not expose CLI-internal arguments in public API signatures or docs.
- Hide/internalize parameters such as: `figdir`, `cfg`, `stage`, `artifact_stem`, `artifact_figdir`, `savefig_kwargs`, and similar routing/plumbing arguments.

## Documentation Sync (mandatory)
- Any public API change must update `API_REFERENCE.md` in the same change.

## Notebook Examples (mandatory)
- If public API surface changes, update notebooks under `notebooks/` that demonstrate the affected functions.

## Change Reporting (mandatory)
- Always include file paths and line numbers for any code changes you make, so I can verify quickly.

## Environment Notes
- On the HPC, the project environment is managed with `micromamba` rather than `conda`. Keep that in mind when comparing or reproducing environments across HPC and local macOS setups.
- On local macOS, prefer validating code in the `scOmnom_env` Conda environment when the base shell is missing project dependencies. This can be used for compile checks, focused tests, and command smoke tests instead of assuming the bare shell reflects the real project runtime.
- Start local Python commands that import Scanpy, Numba, or Matplotlib, including pytest collection, with writable task-specific cache directories, for example `NUMBA_CACHE_DIR=/tmp/numba_cache_scomnom`, `MPLCONFIGDIR=/tmp/matplotlib_cache_scomnom`, and `XDG_CACHE_HOME=/tmp/xdg_cache_scomnom`. Use distinct suffixes for concurrent jobs. Do this on the first invocation rather than waiting for a cache error.
- Treat `RuntimeError: cannot cache function ... no locator available` during import or test collection as a cache-path environment issue. If the cache variables were accidentally omitted, rerun with them without presenting the first attempt as a scOmnom or test failure. Report it only if the correctly configured rerun also fails.
- On the Apple Silicon Mac, scOmnom's scVI, scANVI, and SOLO paths support and should use the Metal Performance Shaders (MPS) accelerator. The Codex filesystem/process sandbox hides the Metal device: a sandboxed process can report `torch.backends.mps.is_available() == False` and silently fall back to CPU even though the same `scOmnom_env` reports MPS as available outside the sandbox. Run non-trivial local scVI/scANVI/SOLO jobs outside the Codex sandbox and verify `torch.backends.mps.is_available()` in that same execution context before submission. Do not infer that MPS support is absent from the sandboxed result, and do not launch long local accelerator jobs sandboxed.
