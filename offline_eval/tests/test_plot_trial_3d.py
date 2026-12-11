"""plot_trial_3d must be able to create a 3d axes next to an apt matplotlib."""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from offline_eval.tools import plot_trial_3d  # noqa: E402,F401  (applies the mpl_toolkits fix)


def test_3d_projection_is_available():
    import matplotlib.pyplot as plt

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot([0, 1], [0, 1], [0, 1])
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    assert buf.tell() > 0
