"""Check file exports retain legends outside the original figure canvas."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from scomnom.plot_utils import PlotArtifact
from scomnom.plotting_api_utils import _save_artifacts_to_file


@pytest.mark.parametrize("count", [1, 2])
def test_file_export_retains_outside_legend(tmp_path, count):
    artifacts = []
    for index in range(count):
        fig, ax = plt.subplots(figsize=(2, 2), dpi=100)
        ax.scatter([0, 1], [0, 1], label="A long reviewed cell-type label")
        ax.legend(loc="upper left", bbox_to_anchor=(1.3, 1))
        artifacts.append(PlotArtifact(stem=f"panel{index}", figdir=tmp_path, fig=fig))
    _save_artifacts_to_file(artifacts, tmp_path / "export.png")
    files = list(tmp_path.glob("*.png"))
    assert len(files) == count
    assert all(plt.imread(path).shape[1] > 350 for path in files)
    for artifact in artifacts:
        plt.close(artifact.fig)


def test_file_export_preserves_explicit_canvas_bbox(tmp_path):
    fig, ax = plt.subplots(figsize=(2, 2), dpi=100)
    ax.scatter([0, 1], [0, 1], label="Outside legend")
    ax.legend(loc="upper left", bbox_to_anchor=(1.3, 1))
    artifact = PlotArtifact(stem="panel", figdir=tmp_path, fig=fig, savefig_kwargs={"bbox_inches": None, "dpi": 100})
    _save_artifacts_to_file([artifact], tmp_path / "canvas.png")
    assert plt.imread(tmp_path / "canvas.png").shape[1] == 200
    plt.close(fig)
