import numpy as np
import pytest

import matplotlib.pyplot as plt


def test_pie_remove():
    fig, ax = plt.subplots()
    pie = ax.pie([2, 3], wedge_labels=["foo", "bar"], autopct="%1.0f%%")
    ax.pie_label(pie, ["baz", "qux"])

    assert len(ax.patches) == 0
    assert len(ax.texts) == 0
    assert pie in ax._children

    pie.remove()
    assert pie not in ax._children
    assert not ax.texts


def test_pie_unpack_backcompat():
    fig, ax = plt.subplots()
    wedges, texts, autotexts = ax.pie(
        [2, 3], labels=["foo", "bar"], autopct="%1.0f%%", labeldistance=None
    )

    assert len(wedges) == 2
    assert isinstance(texts, list)
    assert not texts
    assert len(autotexts) == 2


def _pixels_left_of_axes(fig, ax):
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    bbox = ax.get_window_extent()
    height = img.shape[0]
    # Stay a few pixels clear of the spines.
    left = img[int(height - bbox.y1) + 5:int(height - bbox.y0) - 5, :int(bbox.x0) - 2]
    return int((np.abs(left - 255).sum(axis=-1) > 30).sum())


@pytest.mark.parametrize("clip_on", [False, True])
def test_pie_parts_clip_on(clip_on):
    fig, ax = plt.subplots(figsize=(3, 3), dpi=100, facecolor="white")
    pie = ax.pie([1, 2, 3], wedge_labels=["aaaa", "bbbb", "cccc"],
                 wedge_label_distance=1.1, shadow=True)
    # Move the left half of the pie out of the Axes.
    ax.set_xlim(0, 1.25)
    ax.set_ylim(-1.25, 1.25)
    for part in pie.get_children():
        assert not part.get_clip_on()  # Unclipped by default.
        part.set_clip_on(clip_on)
    outside = _pixels_left_of_axes(fig, ax)
    if clip_on:
        assert outside == 0
    else:
        assert outside > 0


@pytest.mark.parametrize("color, wedge_alpha, expected", [
    ("blue", 0.4, 0.5 * 0.4),  # The pie's alpha compounds the wedge's alpha.
    ("blue", None, 0.5),  # A wedge without alpha gets the pie's alpha.
    ((0, 0, 1, 0.5), None, 0.5),  # Like set_alpha, it replaces the colour's alpha.
])
def test_pie_alpha(color, wedge_alpha, expected):
    fig, ax = plt.subplots(facecolor="white")
    pie = ax.pie([1], colors=[color], wedgeprops={"linewidth": 0, "alpha": wedge_alpha})
    pie.set_alpha(0.5)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())
    x, y = ax.transData.transform((0.3, 0.3))
    red = img[int(img.shape[0] - y), int(x), 0]
    # Pure blue over white: red = 255 * (1 - alpha).
    assert 1 - red / 255 == pytest.approx(expected, abs=0.01)
    assert pie.wedges[0].get_alpha() == wedge_alpha
