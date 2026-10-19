import copy
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scomnom import de_plot_utils as plots, io_utils


def marker_data(labels, with_group=True, empty=False):
    data = ad.AnnData(np.ones((len(labels) * 2, len(labels))))
    data.obs["compartment"] = pd.Categorical([g for g in labels for _ in range(2)])
    data.var_names = [f"GENE_{i}" for i in range(len(labels))]
    data.var["gene_type"] = "protein_coding"
    data.var["gene_chrom"] = "1"
    names = np.empty(1, dtype=[(g, object) for g in labels])
    tables = {}
    for i, group in enumerate(labels):
        names[group] = [data.var_names[i]]
        table = pd.DataFrame({"gene": [data.var_names[i]], "logfoldchanges": [2.], "pvals_adj": [.001]})
        if with_group:
            table.insert(0, "group", group)
        tables[group] = table.iloc[:0].copy() if empty else table
    data.uns["markers"] = {"names": names, "filtered_by_group": tables}
    return data


@pytest.mark.parametrize("storage,with_group,empty", [
    (storage, with_group, empty)
    for storage in ("zarr", "archive", "h5ad")
    for with_group, empty in ((True, False), (False, False), (True, True))
    if not (storage == "h5ad" and empty)
])
def test_group_identity_survives_public_io(tmp_path, storage, with_group, empty):
    labels = ["B/plasma", "T/NK", "myeloid", "platelet/megakaryocyte", "unresolved"]
    data = marker_data(labels, with_group, empty)
    original = copy.deepcopy(data.uns["markers"])
    path = tmp_path / ("markers.h5ad" if storage == "h5ad" else "markers.zarr")
    io_utils.save_dataset(data, path, fmt="h5ad" if storage == "h5ad" else "zarr", archive=storage == "archive")
    if storage == "archive":
        path = Path(str(path) + ".tar.zst")
    restored = io_utils.load_dataset(path)
    keys_before = list(restored.uns["markers"]["filtered_by_group"])
    resolved = plots._filtered_marker_tables_by_group(restored, restored.uns["markers"], "compartment")
    assert set(resolved) == set(labels)
    assert list(restored.uns["markers"]["filtered_by_group"]) == keys_before
    for group, frame in resolved.items():
        pd.testing.assert_frame_equal(frame.reset_index(drop=True),
                                      original["filtered_by_group"][group].reset_index(drop=True), check_dtype=False)
    assert restored.obs["compartment"].astype(str).tolist() == data.obs["compartment"].astype(str).tolist()


def test_unrehydrated_empty_h5ad_table_fails_closed(tmp_path):
    data = marker_data(["B/plasma"], empty=True)
    path = tmp_path / "empty.h5ad"
    io_utils.save_dataset(data, path, fmt="h5ad")
    restored = io_utils.load_dataset(path)
    with pytest.raises(ValueError, match="not a DataFrame"):
        plots._filtered_marker_tables_by_group(restored, restored.uns["markers"], "compartment")


@pytest.mark.parametrize("with_group,empty", [(True, False), (False, False), (True, True)])
def test_sanitization_collision_uses_explicit_identity(tmp_path, with_group, empty):
    data = marker_data(["T/NK", "T_NK"], with_group, empty)
    path = tmp_path / "collision.zarr"
    io_utils.save_dataset(data, path, fmt="zarr", archive=False)
    restored = io_utils.load_dataset(path)
    resolved = plots._filtered_marker_tables_by_group(restored, restored.uns["markers"], "compartment")
    assert set(resolved) == {"T/NK", "T_NK"}
    if not empty:
        assert resolved["T/NK"]["gene"].tolist() == ["GENE_0"]
        assert resolved["T_NK"]["gene"].tolist() == ["GENE_1"]


def test_fresh_group_columns_override_stale_global_keymap():
    data = marker_data(["T/NK", "T_NK"])
    data.uns["__scomnom_keymap__"] = {"safe_to_original": {"T_NK": "T/NK"}}
    resolved = plots._filtered_marker_tables_by_group(data, data.uns["markers"], "compartment")
    assert resolved["T_NK"]["group"].tolist() == ["T_NK"]


@pytest.mark.parametrize("damage", ["unknown", "duplicate", "mixed", "ambiguous"])
def test_invalid_group_identity_fails_without_mutation(damage):
    data = marker_data(["T/NK", "T_NK"])
    tables = data.uns["markers"]["filtered_by_group"]
    if damage == "unknown":
        tables["T/NK"]["group"] = "not_present"
    elif damage == "duplicate":
        tables["T_NK"]["group"] = "T/NK"
    elif damage == "mixed":
        tables["T/NK"] = pd.concat([tables["T/NK"], tables["T_NK"]])
    else:
        tables = {"T_NK": tables["T/NK"].drop(columns="group")}
        data.uns["markers"]["filtered_by_group"] = tables
        data.uns["__scomnom_keymap__"] = {"safe_to_original": {"T_NK": "T/NK"}}
    original = copy.deepcopy(tables)
    with pytest.raises(ValueError, match="group"):
        plots._filtered_marker_tables_by_group(data, data.uns["markers"], "compartment")
    for key, frame in original.items():
        pd.testing.assert_frame_equal(tables[key], frame)


@pytest.mark.parametrize("labels,display_map", [
    (["B/plasma", "T/NK", "myeloid", "platelet/megakaryocyte", "unresolved"], None),
    (["T/NK", "T_NK"], {"T/NK": "C00: slash", "T_NK": "C01: underscore"}),
])
def test_saved_marker_heatmap_receives_all_canonical_group_gene_lists(tmp_path, monkeypatch, labels, display_map):
    data = marker_data(labels)
    path = tmp_path / "saved.zarr"
    io_utils.save_dataset(data, path, fmt="zarr", archive=False)
    restored = io_utils.load_dataset(path)
    selected = {}

    def heatmap(adata, *, genes_by_cluster, groupby, **kwargs):
        actual = set(adata.obs[groupby].astype(str))
        assert actual == set(genes_by_cluster)
        selected.update(genes_by_cluster)
        return []

    for name in ("volcano", "dotplot_top_genes", "violin_grid_genes", "umap_features_grid",
                 "_save_cluster_label_legend"):
        monkeypatch.setattr(plots, name, lambda *a, **k: [])
    monkeypatch.setattr(plots, "heatmap_top_genes", heatmap)
    plots.plot_marker_genes_ranksum(restored, groupby="compartment", markers_key="markers", display_map=display_map)
    expected = {plots._extract_cnn_label((display_map or {}).get(g, g)): [f"GENE_{i}"]
                for i, g in enumerate(labels)}
    assert selected == expected


@pytest.mark.parametrize("labels", [["T/NK", "T_NK"], ["long_cell_alpha", "long_cell_beta"]])
def test_plot_label_collisions_fail_before_artifacts_or_mutation(labels):
    data = marker_data(labels)
    original_obs = data.obs.copy(deep=True)
    original_uns_keys = list(data.uns)
    with pytest.raises(ValueError, match="labels collide"):
        plots.plot_marker_genes_ranksum(data, groupby="compartment", markers_key="markers")
    pd.testing.assert_frame_equal(data.obs, original_obs)
    assert list(data.uns) == original_uns_keys
