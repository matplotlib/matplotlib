from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np


def test_marker_only_step_keeps_stroke_path():
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    line, = ax.step([0, 1, 2], [0, 1, 0], where="post", marker="o", linestyle="None")
    expected = line.get_path().vertices.copy()
    assert len(expected) == 5
    canvas.draw()
    line.set_linestyle("-")
    canvas.draw()
    np.testing.assert_array_equal(line.get_path().vertices, expected)
