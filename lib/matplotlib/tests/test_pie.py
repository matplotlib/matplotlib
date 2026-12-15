import collections
import warnings

import numpy as np
import pytest

import matplotlib.legend as mlegend
import matplotlib.pyplot as plt
from matplotlib import MatplotlibDeprecationWarning
from matplotlib.backend_bases import MouseEvent
from matplotlib.patches import Patch, Shadow, Wedge
from matplotlib.pie import Pie
from matplotlib.text import Text


def test_pie_remove():
    fig, ax = plt.subplots()
    pie = ax.pie([2, 3], wedge_labels=["foo", "bar"], autopct="%1.0f%%")
    ax.pie_label(pie, ["baz", "qux"])
    assert pie in ax._children

    pie.remove()
    assert pie not in ax._children
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not ax.patches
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


def test_pie_legend_entries_are_wedges():
    fig, ax = plt.subplots()
    pie = ax.pie([1, 2], labels=["a", "b"], labeldistance=None, shadow=True)
    line, = ax.plot([0, 1], label="line")
    handles, labels = mlegend._get_legend_handles_labels([ax])
    assert handles == [*pie.wedges, line]
    assert labels == ["a", "b", "line"]
    # The hook Legend uses is private until compound artists are public.
    assert not hasattr(pie, "get_legend_handles")


def test_pie_parts_picked_individually():
    fig, ax = plt.subplots()
    pie = ax.pie([1, 1], startangle=90)  # Wedge 0 is the left half.
    left, right = ax.pie_label(pie, ["left", "right"], distance=1.3)
    for part in pie.get_children():
        part.set_picker(True)
    fig.canvas.draw()
    picked = []
    fig.canvas.mpl_connect("pick_event", lambda event: picked.append(event.artist))

    def click(x, y):
        picked.clear()
        MouseEvent("button_press_event", fig.canvas, x, y, 1)._process()
        return picked

    assert click(*ax.transData.transform((-0.5, 0))) == [pie.wedges[0]]
    assert click(*ax.transData.transform((0.5, 0))) == [pie.wedges[1]]
    for label in [left, right]:
        center = label.get_window_extent().get_points().mean(axis=0)
        assert click(*center) == [label]
    assert click(*ax.transData.transform((0, 1.2))) == []


_SUBLIST_WARNING = "Pie artist returned by Axes.pie"


def test_pie_parts_in_axes_sublists_deprecated():
    fig, ax = plt.subplots()
    pie = ax.pie([1, 2], labels=["a", "b"], labeldistance=1.1, autopct="%1.0f%%",
                 shadow=True)
    line, = ax.plot([0, 1])
    shadows = [child for child in pie.get_children() if isinstance(child, Shadow)]
    assert [shadow.patch for shadow in shadows] == pie.wedges

    # Same order as when Axes.pie added the parts to the Axes directly: each
    # wedge followed by its shadow, then the labels.
    with pytest.warns(MatplotlibDeprecationWarning, match=_SUBLIST_WARNING):
        assert list(ax.patches) == [pie.wedges[0], shadows[0],
                                    pie.wedges[1], shadows[1]]
    with pytest.warns(MatplotlibDeprecationWarning, match=_SUBLIST_WARNING):
        assert [text.get_text() for text in ax.texts] == ["a", "b", "33%", "67%"]
    with pytest.warns(MatplotlibDeprecationWarning, match=_SUBLIST_WARNING):
        assert len(ax.patches) == 4
    with pytest.warns(MatplotlibDeprecationWarning, match=_SUBLIST_WARNING):
        assert ax.texts[-1].get_text() == "67%"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert list(ax.lines) == [line]  # No pie parts, so no warning.
        assert list(ax.artists) == [pie]


def test_pie_label_texts_in_axes_texts_deprecated():
    fig, ax = plt.subplots()
    pie = ax.pie([1, 2], wedge_labels=["x", "y"])
    ax.pie_label(pie, ["p", "q"], distance=1.2)
    with pytest.warns(MatplotlibDeprecationWarning, match=_SUBLIST_WARNING):
        assert [text.get_text() for text in ax.texts] == ["x", "y", "", "", "p", "q"]


def test_axes_sublists_without_pie_parts_do_not_warn():
    fig, ax = plt.subplots()
    patch = ax.add_patch(Wedge((0, 0), 1, 0, 90))
    pie = ax.add_artist(Pie([Wedge((0, 0), 1, 90, 180)], np.array([1.0]), True))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # A Pie that was not made by Axes.pie was never in the sublists.
        assert list(ax.patches) == [patch]
        assert list(ax.artists) == [pie]


@pytest.mark.parametrize("remove", [lambda ax, pie: pie.remove(),
                                    lambda ax, pie: ax.cla()])
def test_removed_pie_parts_leave_axes_sublists(remove):
    fig, ax = plt.subplots()
    pie = ax.pie([1, 2], labels=["a", "b"], labeldistance=1.1)
    remove(ax, pie)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not ax.patches
        assert not ax.texts


def _make_pie_for_draw_count():
    fig, ax = plt.subplots()
    pie = ax.pie([1, 2, 3], labels=["a", "b", "c"], labeldistance=1.1,
                 autopct="%1.0f%%", shadow=True)
    return fig, ax, pie


def _read_sublists(ax):
    with pytest.warns(MatplotlibDeprecationWarning, match=_SUBLIST_WARNING):
        list(ax.patches), list(ax.texts), len(ax.patches), ax.texts[0]


@pytest.mark.parametrize("read_sublists", [False, True])
def test_pie_parts_drawn_once(monkeypatch, read_sublists):
    fig, ax, pie = _make_pie_for_draw_count()
    if read_sublists:
        _read_sublists(ax)
    counts = collections.Counter()
    for cls in (Patch, Text):
        def draw(self, renderer, _orig=cls.draw):
            counts[id(self)] += 1
            return _orig(self, renderer)
        monkeypatch.setattr(cls, "draw", draw)
    fig.canvas.draw()
    monkeypatch.undo()
    parts = pie.get_children()  # Shadows, wedges and all labels.
    assert len(parts) == 3 + 3 + 6
    assert {id(part): counts[id(part)] for part in parts} == {
        id(part): 1 for part in parts}


def test_reading_axes_sublists_does_not_change_rendering():
    images = []
    for read_sublists in [False, True]:
        fig, ax, pie = _make_pie_for_draw_count()
        if read_sublists:
            _read_sublists(ax)
        fig.canvas.draw()
        images.append(np.asarray(fig.canvas.buffer_rgba()).copy())
    np.testing.assert_array_equal(images[0], images[1])
