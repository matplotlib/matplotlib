from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def test_logit_autoscale_near_one():
    fig = Figure()
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.plot([0, 1, 2], [1e-20, 0.5, 1.0])
    ax.set_yscale("logit")
    fig.canvas.draw()
    assert ax.get_ylim()[1] < 1
