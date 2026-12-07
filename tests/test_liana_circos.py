from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection
from matplotlib.patches import FancyArrowPatch

from scomnom.plot_utils import _make_liana_circos_figure


@pytest.mark.parametrize("value_col,inverse_score", [(None, False), ("score", False), ("score", True)])
@pytest.mark.parametrize("scores", [[0.1, 0.1], [1.0, 1.0], [0.1, 0.3]])
def test_circos_weights_export_finite_pdf(value_col, inverse_score, scores):
    interactions = pd.DataFrame(
        {
            "source": ["T cells", "B cells"],
            "target": ["B cells", "T cells"],
            "ligand_complex": ["L1", "L2"],
            "receptor_complex": ["R1", "R2"],
            "score": scores,
        }
    )
    fig = _make_liana_circos_figure(interactions, value_col=value_col, inverse_score=inverse_score)
    assert fig is not None
    try:
        arrows = [patch for patch in fig.axes[0].patches if isinstance(patch, FancyArrowPatch)]
        nodes = [collection for collection in fig.axes[0].collections if isinstance(collection, PathCollection)]
        assert len(arrows) == 2
        assert all(np.isfinite(patch.get_linewidth()) for patch in arrows)
        assert nodes and all(np.isfinite(collection.get_sizes()).all() for collection in nodes)
        if value_col is not None and scores[0] != scores[1]:
            assert sorted(patch.get_linewidth() for patch in arrows) == [1.0, 5.0]
            assert sorted(nodes[0].get_sizes()) == [100.0, 400.0]
        output = BytesIO()
        fig.savefig(output, format="pdf")
        assert output.getvalue().startswith(b"%PDF-")
    finally:
        plt.close(fig)
