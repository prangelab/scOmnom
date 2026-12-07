# Kang tutorial: paired condition analyses with scOmnom

This tutorial follows control and IFN-beta-stimulated PBMCs from eight donors in [Kang et al., GSE96583](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583). It starts with the published filtered count matrices, reviews global and subset annotations, returns refined labels to the global object, and compares conditions using donor-aware differential expression (DE), sample-level activities, differential abundance (DA) and LIANA. The known IFN response provides a biological check on the outputs. See the [PBMC10k tutorial](data-processing-pbmc10k.md) for the raw-plus-CellBender route.

**Review-package revision: 7 December 2026.** The results below come from the completed GEO-input analysis and author-reviewed annotations. The [execution evidence](code/kang_geo_tutorial_evidence.json) identifies their source tables and software. The commands consolidate that analysis into a reader route. The matching scOmnom 0.9.1 package is prepared for co-author review. Release publication and a clean execution of this revised reader route remain pending. Published v0.9.0 is unchanged.

## Prepare the published inputs

Use the documented Python 3.11 environment from the [installation guide](../installation.md). The recorded analysis used Python 3.11.14, pertpy 1.0.3 and scOmnom maintenance commit `e2643cf3701c28fe7b82cdb98c21ca82b86038a4`. Its baseline wheel SHA256 is `a4b3513ca72e1c73dc73b95f016bbd46cb2390fd79bbcd3024315165c3b2c30e`. The reviewed UMAP exports also include the subsequent file-export repair. These identities describe the original validation runtime. They are retained separately from the new 0.9.1 package identity.

Save the linked helpers and mapping files under `code/` in a fresh working directory. Run the [input preparation helper](code/prepare_kang_input.py):

```bash
python code/prepare_kang_input.py \
  --source-dir kang/source_geo \
  --output-dir kang/input \
  --download
mkdir -p results logs
```

The helper downloads the published batch-2 matrices and genetic donor assignments. GSM2560248 contains the pooled control capture and GSM2560249 the pooled stimulated capture. Each contains cells from eight donors. The helper joins the complete condition/barcode identities to the published singlet assignments and splits each capture into eight donor-condition analytical samples. This grouping does not create sixteen independent captures. No Cell Ranger realignment or CellBender reconstruction is needed for these filtered inputs.

Expect **24,366 singlets × 35,635 genes**, sixteen samples and eight complete donor pairs before scOmnom QC. Keep `staging_manifest.json`, `cell_identity.tsv`, `sample_counts.tsv` and `barcode_join_exclusions.tsv`. The helper preserves gene identifiers, records unmatched barcodes and does not import the published cell-type labels into the analysis metadata.

| Concept | Field | Meaning |
| --- | --- | --- |
| Condition | `condition` | `ctrl` or `stim` |
| Biological subject | `donor_id` | Eight donors measured in both conditions |
| Analytical sample | `sample_id` | One donor-condition group |
| Count assay | `counts_raw` | Published filtered integer counts, without CellBender |

**Condition and pooled capture are confounded.** Donor adjustment cannot remove a condition-specific capture effect. Preserve this limitation when interpreting every downstream branch.

## Load, integrate and cluster globally

```bash
scomnom load-and-filter \
  --filtered-sample-dir kang/input/kang_ifnb_10x \
  --metadata-tsv kang/input/metadata.tsv \
  --out results \
  --output-name kang_ifnb.filtered \
  --figdir-name figures \
  --batch-key sample_id \
  --n-jobs 18

scomnom integrate \
  --input-path results/kang_ifnb.filtered.zarr.tar.zst \
  --output-dir results \
  --output-name kang_ifnb.integrated \
  --figdir-name figures \
  --batch-key donor_id \
  --benchmark-n-jobs 8

scomnom cluster-and-annotate \
  --input-path results/kang_ifnb.integrated.zarr.tar.zst \
  --output-dir results \
  --output-name kang_ifnb.clustered.annotated \
  --figdir-name figures \
  --batch-key donor_id

scomnom markers \
  --input-path results/kang_ifnb.clustered.annotated.zarr.tar.zst \
  --output-dir results \
  --output-name kang_ifnb.markers \
  --figdir-name figures \
  --round-id r1_scANVI_compacted \
  --n-jobs 16
```

QC and SOLO retained **11,187 cells × 12,428 genes**, including 5,318 control and 5,869 stimulated cells, all sixteen samples and all eight donors. Inspect per-sample QC thresholds, SOLO scores and retained counts. Published genetic singlet assignments do not exclude all same-donor multiplets. The configured SOLO calling fraction is a prior and does not estimate the residual doublet rate.

Global integration selected **scANVI**. BISC selected resolution **0.40** and produced sixteen groups in `r0_scANVI_BISC`. Compaction joined two compatible groups into compacted C01, leaving fifteen groups in `r1_scANVI_compacted`. Inspect the integration benchmark, BISC score curves, subsample persistence, cluster-evolution tree and compaction evidence. Mixing scores alone do not establish preservation of the IFN response.

These jobs took approximately 13 min for load/filter, 24 min for integration, 11 min for clustering and 16 min for global markers. The GPU jobs used one A100 and eighteen CPUs. CPU stages used sixteen cores. Batch elapsed times include setup and I/O, and exclude queueing and biological review. Follow your site's scheduler instructions for nontrivial analyses.

## Select and refine the T-cell population

Review cell-level and pseudobulk markers alongside canonical genes. CD3D and CD3E support T cells. CCR7 and IL7R help describe memory-like programs. CD8A/CD8B, GZMK, NKG7, GNLY and KLRD1 help distinguish cytotoxic T and NK profiles. CD79A/MS4A1 support B cells, and LYZ, CD14, S100A8/S100A9, FCGR3A and CD68 support myeloid review. Inspect joint expression and detection fractions. Some canonical genes, including TRAC, are absent from the retained feature space in this example, so absence from a plot is not evidence against a lineage.

The selected global clusters are **C02, C03, C04, C05 and C08**, containing **5,016 T-enriched cells**. Both NK clusters, global C09 and C10, remain in the parent object. This is a T-cell refinement. The filenames retain `tnk_refinement` to match the recorded execution.

The [subset mapping](code/kang_geo_t_subset.tsv) has two tab-delimited columns without a header:

```bash
scomnom adata-ops subset \
  --input-path results/kang_ifnb.clustered.annotated.zarr.tar.zst \
  --subset-mapping-tsv code/kang_geo_t_subset.tsv \
  --round-id r1_scANVI_compacted \
  --output-dir results \
  --output-format zarr

SUBSET=results/subsets/kang_ifnb.clustered.annotated__subset_tnk_refinement.zarr.tar.zst

scomnom integrate \
  --input-path "$SUBSET" \
  --output-dir results \
  --output-name kang_ifnb.tnk_refinement.integrated \
  --figdir-name figures \
  --batch-key donor_id \
  --benchmark-n-jobs 8

scomnom cluster-and-annotate \
  --input-path results/kang_ifnb.tnk_refinement.integrated.zarr.tar.zst \
  --output-dir results \
  --output-name kang_ifnb.tnk_refinement.clustered.annotated \
  --figdir-name figures \
  --batch-key donor_id

scomnom markers \
  --input-path results/kang_ifnb.tnk_refinement.clustered.annotated.zarr.tar.zst \
  --output-dir results \
  --output-name kang_ifnb.tnk_refinement.markers \
  --figdir-name figures \
  --round-id r3_scANVI_compacted \
  --n-jobs 16
```

The subset contains 2,256 control and 2,760 stimulated cells with all eight donor pairs. Subset integration selected **scANVI**, followed by BISC resolution **1.80** and fourteen groups in `r3_scANVI_compacted`. Subsetting took about 5 min, integration 10 min, clustering 11 min and markers 17 min. The subset inherits the global rounds before adding its own rounds.

### Review the Unknown groups

Seven children were initially Unknown. The table links their subset codes to their codes after merge-back. Codes are local to their round and can change after ordering by size.

| Child | Merged code | Cells | Approved label |
| --- | --- | ---: | --- |
| C02 | C04 | 635 | CCR7+ IL7R+ T cells |
| C03 | C07 | 439 | CCR7+ IL7R+ T cells, IFN-high |
| C06 | C14 | 365 | CCR7+ IL7R+ T cells |
| C08 | C16 | 234 | GZMK+ CD8 T cells, IFN-high |
| C09 | C17 | 233 | T cells, heat-shock-high |
| C11 | C19 | 200 | GZMK+ CD8 T cells |
| C13 | C22 | 73 | T/platelet mixed |

These are descriptive labels. CCR7 and IL7R do not alone establish a naive CD4 subtype, and a heat-shock program does not automatically justify cell removal. The mixed group expresses PPBP or PF4 in all 73 cells, with CD3D or CD3E also detected in 54. It occurs across all eight donors. The evidence supports a separate mixed category but does not prove that every cell is a doublet. Retain these cells and exclude that category from the primary T-cell DE group.

## Merge the child partition back into the parent

Preserve distinct groups during label-based merge-back. The [global identity map](code/kang_geo_global_ids.tsv) prefixes each parent label with `Global_Cxx`. The [child identity map](code/kang_geo_tnk_auto.tsv) prefixes each original child label with `TNK_Cxx`. These temporary identity strings preserve memberships, including repeated automatic names. Apply the final biological review after the merge.

```bash
scomnom adata-ops rename \
  --input-path results/kang_ifnb.markers.zarr.tar.zst \
  --output-dir results/global_ids \
  --output-name global_ids \
  --output-format zarr \
  --round-id r1_scANVI_compacted \
  --rename-idents-file code/kang_geo_global_ids.tsv \
  --rename-round-name global_ids \
  --no-collapse-same-labels --set-active

scomnom adata-ops rename \
  --input-path results/kang_ifnb.tnk_refinement.markers.zarr.tar.zst \
  --output-dir results/child \
  --output-name tnk_auto \
  --output-format zarr \
  --round-id r3_scANVI_compacted \
  --rename-idents-file code/kang_geo_tnk_auto.tsv \
  --rename-round-name tnk_auto \
  --no-collapse-same-labels --set-active

scomnom adata-ops annotation-merge \
  --input-path results/global_ids/global_ids.zarr.tar.zst \
  --child-path results/child/tnk_auto.zarr.tar.zst \
  --output-dir results/merged \
  --output-format zarr \
  --round-id r2_global_ids \
  --child-round-id r4_tnk_auto \
  --annotation-merge-round-name tnk_refined

MERGED=results/merged/global_ids__annotation_merge_r3_tnk_refined.zarr.tar.zst
```

The merged object contains **24 fine clusters**. All 5,016 selected cells receive child labels. The **6,171 nonselected cells** retain their parent memberships. Counts, axes, donor metadata, prior rounds and the global UMAP were preserved in the recorded merge checks. The subset UMAP belongs to the child checkpoint. The measured merge batch took 1 h 41 min, including renaming, archive I/O and validation.

Recompute markers for the new partition:

```bash
scomnom markers \
  --input-path "$MERGED" \
  --output-dir results/fine_markers \
  --output-name kang_ifnb.fine.markers \
  --figdir-name figures \
  --round-id r3_tnk_refined \
  --n-jobs 16
```

This marker stage took 24 min. Use it to review the remaining parent-derived groups. Merged C00 and C01 have CD14-lineage evidence and become **CD14 monocytes** and **CD14 monocytes, IFN-high**. C21 has HLA-II, LYZ, TYROBP and antigen-presentation evidence, with little CD1C detection. Label it **HLA-II-high myeloid APCs** without forcing a cDC2 identity. C23 expresses a pDC program including CLEC4C, LILRA4, GZMB and TCF4, together with ISGs. Label it **pDCs, IFN-high**. Its 29 retained cells are all stimulated, which does not establish absence of control pDCs in the original samples.

## Apply the reviewed fine and broad annotations

The [reviewed fine map](code/kang_geo_reviewed_labels.tsv) covers all 24 merged groups and applies the eleven approved label changes. Thirteen labels retain their existing identity strings. The [broad map](code/kang_geo_state_to_broad.tsv) covers the same partition and groups it into eight categories.

**Review mappings before using them.** Matching dimensions and cluster counts do not prove matching cell memberships. A fresh partition needs its own marker review. The following preflight checks original counts, sample metadata and mapping coverage after that review:

```bash
python code/check_kang_annotation_input.py \
  --input "$MERGED" \
  --filtered results/kang_ifnb.filtered.zarr.tar.zst \
  --mapping code/kang_geo_state_to_broad.tsv \
  --round-id r3_tnk_refined \
  --reviewed-mapping \
  --report results/annotation_preflight.json

scomnom adata-ops rename \
  --input-path "$MERGED" \
  --output-dir results/annotation \
  --output-name kang_ifnb.fine_reviewed \
  --output-format zarr \
  --round-id r3_tnk_refined \
  --rename-idents-file code/kang_geo_reviewed_labels.tsv \
  --rename-round-name tnk_reviewed \
  --no-collapse-same-labels --set-active

FINE=results/annotation/kang_ifnb.fine_reviewed.zarr.tar.zst
FINE_ROUND=r4_tnk_reviewed

scomnom adata-ops rename \
  --input-path "$FINE" \
  --output-dir results/annotation \
  --output-name kang_ifnb.broad_reviewed \
  --output-format zarr \
  --round-id "$FINE_ROUND" \
  --rename-idents-file code/kang_geo_state_to_broad.tsv \
  --rename-round-name broad_reviewed \
  --collapse-same-labels --no-set-active

BROAD=results/annotation/kang_ifnb.broad_reviewed.zarr.tar.zst
BROAD_ROUND=r5_broad_reviewed
```

These variables describe a fresh execution of the route above. **Use the actual round IDs reported by your commands.** The archived execution had an additional exploratory broad round before review, so its reviewed rounds are **r5_tnk_reviewed** and **r6_broad_reviewed**. Do not recreate that exploratory round to match its numbering. Each command below explicitly selects the intended round.

![Reviewed fine annotation](panels/kang_geo_20261124_fine_annotation.png)

Twenty-four reviewed fine clusters in the preserved global embedding. [Vector PDF](panels/kang_geo_20261124_fine_annotation.pdf).

![Reviewed broad annotation](panels/kang_geo_20261124_broad_annotation.png)

Eight broad groups. The three small categories remain in the object. [Vector PDF](panels/kang_geo_20261124_broad_annotation.pdf).

## Check donor support

The [support helper](code/audit_kang_sample_support.py) counts every population in every sample, including zeros. It checks the original counts and reports both eligible libraries and complete pairs. Run it after reviewing the mapping:

```bash
python code/audit_kang_sample_support.py \
  "$FINE" \
  results/kang_ifnb.filtered.zarr.tar.zst \
  code/kang_geo_state_to_broad.tsv \
  results/support_audit \
  --round-id "$FINE_ROUND" \
  --min-complete-pairs 3
```

Use at least **20 cells per sample-population library** and **three complete donor pairs** to select the primary populations. These are separate from the native DE requirement for eligible libraries in each condition.

| Broad identity | Cells | Complete pairs at ≥20 cells | Broad target ID |
| --- | ---: | ---: | --- |
| T cells | 4,943 | 8 | 0 |
| CD14 monocytes | 3,290 | 8 | 1 |
| B cells | 1,178 | 7 | 2 |
| NK cells | 822 | 6 | 3 |
| FCGR3A monocytes | 756 | 4 | 4 |
| Myeloid APCs | 96 | 0 | Excluded |
| T/platelet mixed | 73 | 0 | Excluded |
| Dendritic cells | 29 | 0 | Excluded |

Fine states often have little cross-condition support. Combining marker-supported states asks a broad cell-type question. Unsupported groups remain annotated and do not become null biological results. Target IDs 0–4 refer to this reviewed broad partition. Resolve them again if your partition differs.

## Run donor-aware pseudobulk DE

```bash
scomnom de \
  --input-path "$BROAD" \
  --output-dir results/lineage_de \
  --output-name kang_ifnb.broad.ctrl_vs_stim.de \
  --round-id "$BROAD_ROUND" \
  --target-groups 0,1,2,3,4 \
  --run pseudobulk \
  --condition-keys condition \
  --contrasts ctrl_vs_stim \
  --replicate-key sample_id \
  --pb-covariates donor_id \
  --pb-counts-layer counts_raw \
  --no-pb-allow-x-counts \
  --pb-store-key scomnom_de_broad \
  --de-decoupler-source pseudobulk \
  --no-prune-uns-de \
  --n-jobs 4 --max-workers 4 \
  --figure-formats png --figure-formats pdf
```

The model is `~ donor_id + condition`, fitted to integer count pseudobulks with PyDESeq2. It uses all eligible libraries with donor adjustment. This command does not separately restrict fitting to complete pairs. Inspect the included libraries, particularly where one condition fails the cell threshold. `counts_raw` remains authoritative after normalization changes `X`.

**The native contrast is ctrl relative to stim. Negative log2 fold changes indicate higher expression in stim.** Read this convention before interpreting the volcano plots. The run took about 10 min, including enrichment, plots and saving.

| Population | Tested genes | FDR < 0.05 | Of these, higher in stim |
| --- | ---: | ---: | ---: |
| T cells | 540 | 280 | 135 |
| CD14 monocytes | 915 | 766 | 386 |
| B cells | 625 | 223 | 136 |
| NK cells | 538 | 206 | 122 |
| FCGR3A monocytes | 1,023 | 423 | 282 |

Native gene filtering requires at least 100 total counts and detection in at least 25% of cells in either condition. The tested universe is therefore smaller than the 12,428 retained features. Inspect adjusted P values within each population contrast. IFIT1, IFIT2, IFIT3, IFI44L, MX1, IFI6, ISG15 and IRF7 are higher in stimulated cells at FDR < 0.05 in all five populations: **40 of 40 gene-population checks**.

Native volcano plots: [T cells](panels/kang_geo_20261124_DE_C00.png), [CD14 monocytes](panels/kang_geo_20261124_DE_C01.png), [B cells](panels/kang_geo_20261124_DE_C02.png), [NK cells](panels/kang_geo_20261124_DE_C03.png), [FCGR3A monocytes](panels/kang_geo_20261124_DE_C04.png). Matching PDFs are supplied beside the PNGs.

The DE stage also exports configured MSigDB, DoRothEA and PROGENy summaries from gene-level statistics. Retain tied-ranking warnings from GSEA and inspect failures of consensus constituents. A displayed adjusted P value of zero reflects numerical precision.

## Run paired sample-level activities

Cluster activities describe annotation profiles. DE-associated activities use gene-level test statistics. Sample-level activities instead score one count pseudobulk per sample and population before comparing conditions within donors. Start this branch from `$BROAD`:

```bash
scomnom enrichment sample \
  --input-path "$BROAD" \
  --output-dir results/sample_enrichment \
  --output-name kang_ifnb.broad.ctrl_vs_stim.sample_activity \
  --round-id "$BROAD_ROUND" \
  --target-groups 0,1,2,3,4 \
  --counts-layer counts_raw \
  --replicate-key sample_id \
  --condition-key condition \
  --contrast ctrl:stim \
  --covariates donor_id \
  --subject-key donor_id \
  --min-cells-per-replicate-group 20 \
  --min-complete-subjects 3 \
  --decoupler-method consensus \
  --decoupler-consensus-methods ulm,mlm,wsum \
  --plot-activity STAT1,STAT2,IRF9 \
  --figure-formats png,pdf
```

The model retains complete donor pairs after library QC. Count pseudobulks become log-CPM for scoring. OLS uses donor fixed effects, HC3 standard errors and Student t inference. The `ctrl:stim` coefficient is negative for higher activity in stim. Raw activity-score signs do not describe a condition effect.

Inspect scores, contrasts, `pseudobulk_qc.tsv`, exclusions, model audit and resource provenance. The run exported **125,394 activity observations** and **11,400 contrast rows**. Of these, 9,070 fitted successfully and 2,330 lacked sufficient target overlap. There were 512 contrasts at native family FDR < 0.05. The batch took about 9 min.

Hallmark interferon-alpha response, Hallmark interferon-gamma response, STAT1, STAT2 and IRF9 point toward stimulation in all five populations. **15 of 25** pass their original population-resource-contrast FDR threshold. Selecting these readouts for a figure does not restrict multiple-testing correction to these checks.

MSigDB MLM failed because of linear dependency, so its consensus retained **ULM and WSUM**. PROGENy and DoRothEA retained **ULM, MLM and WSUM**. Report these actual methods and retain the resource hashes. See the [sample-enrichment reference](../markers-and-de/enrichment.md#sample-enrichment).

![IFN gene and activity checks](panels/kang_geo_20261124_ifn_summary.png)

Both panels multiply native ctrl-first effects by −1, so positive values indicate higher expression or activity in stim. Stars retain the original analysis-family FDR < 0.05. Gene and activity effects use different scales. [Vector PDF](panels/kang_geo_20261124_ifn_summary.pdf).

## Run DA on the fine partition

Use `$FINE` for redistribution among fine states. Milo uses the preserved global representation, including the unselected lineages:

```bash
scomnom da \
  --input-path "$FINE" \
  --output-dir results/state_da \
  --output-name kang_ifnb.fine.ctrl_vs_stim.da \
  --figdir-name figures \
  --round-id "$FINE_ROUND" \
  --condition-keys condition \
  --replicate-key sample_id \
  --covariates donor_id \
  --method glm --method clr --method milo \
  --milo-scale balanced \
  --n-jobs 16
```

Read zero-inclusive sample counts, GLM/CLR results, Milo coverage, grouped regions and diagnostics together. DA effects describe stim relative to ctrl. Strong separation between condition-associated states does not by itself establish a change in broad-cell-type abundance. Inspect sparse support, perfect separation and extreme-effect flags before interpretation. Overlapping neighborhoods are not independent biological findings. scCODA was not run in this example.

The fine-state analysis gave 20/24 significant GLM condition effects and 24/24 significant CLR comparisons at FDR < 0.05. Three GLM fits carried warnings and require inspection. Balanced Milo retained 653 neighborhoods, tested 103 after support filtering and identified 93 at spatial FDR ≤ 0.05. Five grouped regions covered 3,913 unique cells, or 35.0% of the object. Read these results with the support and effect-review flags.

In the archived analysis, the reviewed fine labels were applied to existing marker, DA and fine-LIANA tables. Memberships were unchanged, and all numerical values in the **52 reused tables** were preserved. The models were not rerun. Original fine figures retain their original labeling and provenance and are not presented here as newly rendered reviewed outputs.

## Run pooled LIANA at both annotation scales

For broad cell types:

```bash
scomnom ccc liana \
  --input-path "$BROAD" \
  --output-dir results/ccc_broad \
  --output-name kang_ifnb.broad.ccc_liana \
  --figdir-name figures \
  --round-id "$BROAD_ROUND" \
  --condition-key condition \
  --condition-value ctrl --condition-value stim \
  --input-mode lognorm \
  --n-jobs 16
```

LIANA uses `lognorm_counts_raw`, derived by normalization to 10,000 and log1p, with the consensus resource, rank aggregation and 1,000 permutations. The broad run exported **1,468 ctrl** and **2,046 stim** interactions. Each condition also has a top-250 table. Retain the full rankings, source-target summaries, route-family summaries and settings. The batch took about 9 min.

![Pooled broad LIANA comparison](panels/kang_geo_20261124_pooled_LIANA.png)

Native source-target mean-score comparison. Pooled discovery does not provide a donor-paired test. [Vector PDF](panels/kang_geo_20261124_pooled_LIANA.pdf).

The archived fine-state screen exported 6,076 ctrl and 11,329 stim interactions.

To inspect fine-state communication, repeat this command with `--input-path "$FINE"`, `--round-id "$FINE_ROUND"`, `--output-dir results/ccc_fine` and `--output-name kang_ifnb.fine.ccc_liana`. Keep its discovery candidates separate from broad candidates. Small condition-specific states can have limited paired support.

## Compare LIANA scores within donors

Combine both conditions' top tables with the [candidate helper](code/prepare_kang_paired_liana.py). Replace `r5_broad_reviewed` in the path below with the actual broad round and use the report folder emitted by your run:

```bash
python code/prepare_kang_paired_liana.py \
  results/ccc_broad/tables/ccc_liana_r5_broad_reviewed_round1/condition__condition \
  results/ccc_broad/candidates.tsv

scomnom ccc liana-paired \
  --input-path results/ccc_broad/kang_ifnb.broad.ccc_liana.zarr.tar.zst \
  --output-dir results/ccc_paired_broad \
  --output-name kang_ifnb.broad.ccc_liana_paired \
  --figdir-name figures \
  --round-id "$BROAD_ROUND" \
  --candidate-events results/ccc_broad/candidates.tsv \
  --max-edges 500 \
  --condition-key condition \
  --compare-level ctrl --compare-level stim \
  --input-mode lognorm \
  --sample-key sample_id \
  --subject-key donor_id \
  --design paired \
  --min-sender-cells 5 --min-receiver-cells 5 \
  --min-complete-pairs 3 \
  --n-jobs 16
```

The union contains at most 500 candidates, so that limit retains all candidates from both top-250 tables. The reviewed broad run contained **397 unique candidates**, of which **208** had sufficient support for testing. Missing scores reflect low sender/receiver counts. Paired Wilcoxon testing gave **127/208 edges at FDR < 0.05**, with 85 higher in stim and 42 higher in ctrl. Route-family summaries gave **44/69** significant tests, with 25 higher in stim and 19 higher in ctrl. The batch took about 8 min.

The native paired difference is **ctrl minus stim**, so negative values indicate higher scores in stim. Inspect donor-condition scores, missingness, complete pairs and effect sizes alongside FDR.

![Paired broad LIANA effects](panels/kang_geo_20261124_paired_LIANA_edges.png)

Native paired rank-biserial effects, oriented as ctrl relative to stim. [Vector PDF](panels/kang_geo_20261124_paired_LIANA_edges.pdf).

The archived fine comparison had 465 candidates and one eligible edge, with FDR 0.25. The support gate withheld inference on the remaining candidates.

For the fine comparison, build a separate candidate union from `results/ccc_fine/` and rescore its checkpoint with `$FINE_ROUND`, using distinct output names and directories. Broad and fine screens select different candidates and comparison units. Their discovery counts do not constitute a controlled power comparison. LIANA supplies expression-based hypotheses and does not establish physical contact, secretion or receptor activation. Route-family labels can be resource-backed or descriptive heuristics.

## Expected outcomes and limitations

The completed GEO chain retains 11,187 cells and all eight donor pairs. Refinement replaces five T-enriched parent groups with fourteen children, producing 24 fine clusters while preserving 6,171 unselected cells. The reviewed broad round contains eight categories. Five support the primary donor-aware comparisons. All forty selected IFN gene checks and all 25 activity checks point toward stimulation, with forty and fifteen passing their original family FDR thresholds, respectively.

The three small groups remain annotated. The mixed T/platelet group is excluded from primary T-cell DE. Four pairs in FCGR3A monocytes provide less precision than eight. Absence of a significant result does not establish absence of a response. Condition/capture confounding limits causal interpretation even when the expected IFN program is recovered.

DE, activity, DA and CCC are separate branches. The latest LIANA checkpoint does not automatically contain earlier branches. Retain original counts, metadata, round identities, mappings, resources, software hashes, settings and logs. Scratch storage is temporary.

## Troubleshooting

| Problem | Check and response |
| --- | --- |
| Input dimensions differ | Check GEO batch 2, published singlet joins, exclusions and source checksums. The older re-aligned GRCh38 series is a separate analysis. |
| Clustering differs | Inspect integration/BISC outputs and review the new markers. Do not transfer mappings by cluster number alone. |
| Mapping preflight passes but labels look wrong | It checks counts and coverage, not biological equivalence to the archived partition. Review the cell memberships and markers. |
| Round IDs differ | Read the allocated IDs from the log and update variables. Do not add an exploratory round solely to match archived numbers. |
| Distinct states collapse on merge | Retain unique Global_Cxx and TNK_Cxx strings and check nonselected memberships after reloading. |
| Rare groups fail inference | Keep their annotations and report the support exclusion. |
| Effect signs appear inconsistent | DE, sample activities and paired CCC are ctrl-first here. DA describes stim relative to ctrl. |
| MSigDB MLM or GSEA warnings appear | Report the retained consensus methods and tied-ranking diagnostics. |
| Milo effects are extreme | Read sample support, coverage and effect-review flags before interpreting them. |
| Paired LIANA candidates are missing from effects | Check donor scores and missingness. Unsupported candidates do not enter inference. |

The current source tables and copied figures are identified in the [execution evidence](code/kang_geo_tutorial_evidence.json). Historical GRCh38 inputs, packages and figures retain their original provenance.
