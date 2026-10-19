from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from scomnom import de_plot_utils, plot_utils


def offsets(artifact):
    return np.concatenate([np.asarray(c.get_offsets()) for c in artifact.fig.axes[0].collections])


@pytest.mark.parametrize("pvalues, expected", [
    ([0.0, 0.0], [[-2.0, 300.0], [2.0, 300.0]]),
    ([0.0, 0.01], [[-2.0, 300.0], [2.0, 2.0]]),
    ([0.001, 0.01], [[-2.0, 3.0], [2.0, 2.0]]),
])
def test_volcano_preserves_zero_pvalues_and_input(pvalues, expected):
    table = pd.DataFrame({"gene": ["A", "B"], "padj": pvalues,
                          "log2FoldChange": [-2.0, 2.0]})
    original = table.copy(deep=True)
    artifact, = de_plot_utils.volcano(table, label_genes=["A", "B"])
    np.testing.assert_allclose(offsets(artifact), expected)
    assert {t.get_text() for t in artifact.fig.axes[0].texts} == {"A", "B"}
    assert all(np.isfinite(t.get_position()).all() for t in artifact.fig.axes[0].texts)
    pd.testing.assert_frame_equal(table, original, check_exact=True)


def test_volcano_rejects_invalid_statistics_but_keeps_zero():
    table = pd.DataFrame({
        "gene": ["zero", "negative", "nan", "infinite", "large", "bad_lfc", "nan_lfc"],
        "padj": [0.0, -0.01, np.nan, np.inf, 1.1, 0.01, 0.01],
        "log2FoldChange": [2.0, 2.0, 2.0, 2.0, 2.0, np.inf, np.nan],
    })
    artifact, = de_plot_utils.volcano(table, top_label_n=0)
    np.testing.assert_allclose(offsets(artifact), [[2.0, 300.0]])


@pytest.mark.parametrize("pvalues", [[0.1, 1.0], [-1.0, np.inf], [np.nan, np.nan]])
def test_volcano_placeholder_has_no_points(pvalues):
    table = pd.DataFrame({"gene": ["A", "B"], "padj": pvalues,
                          "log2FoldChange": [2.0, -2.0]})
    artifact, = de_plot_utils.volcano(table)
    assert not artifact.fig.axes[0].collections
    assert any(t.get_text().startswith("No ") for t in artifact.fig.axes[0].texts)


def test_volcano_zero_values_use_central_artifact_persistence(tmp_path, monkeypatch):
    monkeypatch.setattr(plot_utils, "ROOT_FIGDIR", None)
    plot_utils.setup_scanpy_figs(tmp_path, formats=["png", "pdf"])
    table = pd.DataFrame({"gene": ["A"], "padj": [0.0], "log2FoldChange": [2.0]})
    with plot_utils.capture_plot_artifacts() as artifacts:
        de_plot_utils.volcano(table, artifact_stem="zero", artifact_figdir=Path("volcano"))
    assert len(artifacts) == 1 and isinstance(artifacts[0], plot_utils.PlotArtifact)
    np.testing.assert_allclose(offsets(artifacts[0]), [[2.0, 300.0]])
    assert not list(tmp_path.rglob("zero.*"))
    plot_utils.persist_plot_artifacts(artifacts)
    assert len(list(tmp_path.rglob("zero.png"))) == 1
    assert len(list(tmp_path.rglob("zero.pdf"))) == 1
