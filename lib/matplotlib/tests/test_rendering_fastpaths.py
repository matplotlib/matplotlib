"""Proposed upstream tests for observable behavior, not timing assertions.

Run these against stock and the candidate. The font test specifically catches
V5's stale SFNT cache; no access to candidate-only implementation is needed.
"""
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox


def test_font_table_override_is_observed_and_restored(monkeypatch):
    fig = Figure(figsize=(6, 4))
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.plot([0, 1, 2], [0, 1, 0])
    text = ax.text(0.3, 0.7, "font metrics", fontsize=17)

    def snapshot():
        canvas.draw()
        return (np.asarray(canvas.buffer_rgba()).copy(),
                text.get_window_extent(canvas.get_renderer()).bounds)

    native = FT2Font.get_sfnt_table
    before, original_extent = snapshot()  # Warm native font metrics.
    calls = []

    def changed(font, table_name):
        calls.append(table_name)
        table = native(font, table_name)
        if table is not None and table_name == "OS/2":
            table = dict(table)
            table["sTypoAscender"] += 480
        return table

    # A custom reader must not be bypassed by cached native data. Repeated
    # calls must still reach it, and must not poison native cache entries.
    with monkeypatch.context() as mp:
        mp.setattr(FT2Font, "get_sfnt_table", changed)
        _, changed_extent = snapshot()
        assert calls
        assert changed_extent != original_extent
        calls.clear()
        snapshot()
        assert calls

    after, restored_extent = snapshot()
    assert restored_extent == original_extent
    np.testing.assert_array_equal(after, before)


@pytest.mark.parametrize("x,y", [
    ([], []), ([1], []), ([], [1]), ([1], [2, 3]),
    ([1, 2], [3]), ([1, 2], [3, 4]),
    (np.arange(6.)[::2], np.arange(3.)[::-1]),
    (np.ma.array([1., 2.], mask=[False, True]), [3., 4.]),
])
def test_line_vertex_allocation_matches_broadcast(x, y):
    line = Line2D(x, y)
    vertices = line.get_path().vertices
    x_arr, y_arr = (np.ma.asarray(v, dtype=float).filled(np.nan) for v in (x, y))
    expected = np.column_stack(np.broadcast_arrays(x_arr, y_arr)).astype(float)
    # Empty, broadcast, non-contiguous and masked inputs retain values and layout.
    np.testing.assert_array_equal(vertices, expected)
    assert vertices.dtype == np.float64
    assert vertices.flags.c_contiguous


@pytest.mark.parametrize("points", [
    [[3., 4.], [1., 2.]], [[0., -0.], [-0., 0.]],
    [[np.nan, 1.], [2., 3.]], [[np.inf, -np.inf], [0., 1.]],
])
def test_bbox_extrema_match_reductions(points):
    bbox = Bbox(points)
    p = bbox.get_points()
    actual = np.asarray([bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax])
    expected = np.asarray([np.min(p[:, 0]), np.min(p[:, 1]),
                           np.max(p[:, 0]), np.max(p[:, 1])])
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))


def test_bbox_union_respects_subclass_extrema():
    class CustomBbox(Bbox):
        @property
        def xmin(self):
            return super().xmin - 10

    lhs = CustomBbox([[0, 1], [2, 3]])
    rhs = Bbox([[1, 0], [4, 4]])
    np.testing.assert_array_equal(Bbox.union([lhs, rhs]).get_points(),
                                  [[-10, 0], [4, 4]])


def test_metric_cache_preserves_tex_preamble_and_mutable_font_properties():
    import matplotlib as mpl
    from matplotlib.font_manager import FontProperties
    from matplotlib.text import _get_text_metrics_with_cache

    class Renderer:
        def __init__(self):
            self.calls = []

        def get_text_width_height_descent(self, text, prop, ismath):
            assert isinstance(prop, FontProperties)
            value = (prop.get_size(), mpl.rcParams['text.latex.preamble'])
            self.calls.append(value)
            return value

    renderer = Renderer()
    props = FontProperties(size=10)
    def measure():
        return _get_text_metrics_with_cache(renderer, "x", props, "TeX", 100)

    with mpl.rc_context({"text.latex.preamble": "A"}):
        assert measure() == (10, "A")
        assert measure() == (10, "A")
        props.set_size(12)
        assert measure() == (12, "A")
        with mpl.rc_context({"text.latex.preamble": "B"}):
            assert measure() == (12, "B")
        assert measure() == (12, "A")
    assert renderer.calls == [(10, "A"), (12, "A"), (12, "B")]


def test_custom_font_copy_remains_visible(monkeypatch):
    from matplotlib.font_manager import FontProperties
    from matplotlib.text import _get_text_metrics_with_cache

    class Renderer:
        def get_text_width_height_descent(self, text, prop, ismath):
            return prop.get_size()

    props = FontProperties(size=10)
    renderer = Renderer()
    old_copy = FontProperties.copy

    def copy_at_new_size(self):
        result = old_copy(self)
        result.set_size(20)
        return result

    with monkeypatch.context() as mp:
        mp.setattr(FontProperties, "copy", copy_at_new_size)
        assert _get_text_metrics_with_cache(renderer, "x", props, False, 100) == 20


def test_font_lookup_snapshot_mutation_and_rc_aliases():
    from matplotlib import rc_context
    from matplotlib.font_manager import FontProperties, fontManager
    fp = FontProperties(family='DejaVu Sans', weight='normal')
    normal, = fontManager._find_fonts_by_props(fp)
    fp.set_weight('bold')
    bold, = fontManager._find_fonts_by_props(fp)
    assert bold != normal
    fp.set_weight('normal')
    assert fontManager._find_fonts_by_props(fp) == [normal]
    fp.set_family('sans-serif')
    with rc_context({'font.sans-serif': ['DejaVu Sans']}):
        assert fontManager._find_fonts_by_props(fp) == [normal]
    with rc_context({'font.sans-serif': ['DejaVu Serif']}):
        assert fontManager._find_fonts_by_props(fp) != [normal]


@pytest.mark.parametrize('marker', [0, 1, 2, 3, '|', '_', '', 'None'])
def test_marker_copy_independent_geometry(marker):
    import copy
    from matplotlib.markers import MarkerStyle
    m = MarkerStyle(marker)
    n = MarkerStyle(m)
    np.testing.assert_array_equal(n.get_path().vertices, m.get_path().vertices)
    assert n.get_path() is not m.get_path()
    assert n.get_path().vertices.flags.writeable
    assert not np.shares_memory(n.get_path().vertices, m.get_path().vertices)
    np.testing.assert_array_equal(n.get_transform().get_matrix(),
                                  m.get_transform().get_matrix())
    if n.get_path().vertices.size:
        n.get_path().vertices[0, 0] += 1.
        assert n.get_path().vertices[0, 0] != m.get_path().vertices[0, 0]
    # Inversion and child invalidation remain independent.
    np.testing.assert_array_equal(copy.deepcopy(m).get_transform().get_matrix(),
                                  m.get_transform().get_matrix())


def test_path_deepcopy_custom_state_and_aliasing():
    import copy
    from matplotlib.path import Path
    p = Path(np.array([[0., 1.], [2., 3.]]), readonly=True)
    p.extra = {'same_vertices': p.vertices, 'cycle': p}
    q = copy.deepcopy(p)
    assert q.extra['same_vertices'] is q.vertices
    assert q.extra['cycle'] is q
    assert not q.readonly
    assert q.vertices.flags.writeable
    assert not np.shares_memory(p.vertices, q.vertices)


@pytest.mark.parametrize('reverse,strided', [(False, False), (True, False),
                                             (False, True), (True, True)])
def test_repeated_collection_fallback_matches_exact_path(reverse, strided):
    from matplotlib.collections import PathCollection
    from matplotlib.path import Path

    class CustomPath(Path):
        pass

    vs = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [0., 0.]])
    if strided:
        larger = np.zeros((len(vs), 4))
        larger[:, ::2] = vs
        vs = larger[:, ::2]
    if reverse:
        vs = vs[::-1]
    codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]

    def render(cls):
        f = Figure(figsize=(3, 2))
        canvas = FigureCanvasAgg(f)
        ax = f.subplots()
        offsets = np.random.default_rng(1).random((128, 2))
        path = cls(vs, codes)
        collection = PathCollection([path], sizes=[12], offsets=offsets,
                                    offset_transform=ax.transData,
                                    facecolors=np.random.default_rng(2).random((128,4)),
                                    edgecolors='black')
        ax.add_collection(collection)
        ax.set_xlim(-.1, 1.1)
        ax.set_ylim(-.1, 1.1)
        canvas.draw()
        return np.array(canvas.buffer_rgba())
    np.testing.assert_array_equal(render(Path), render(CustomPath))


@pytest.mark.parametrize("aa", [True, False])
@pytest.mark.parametrize("angle", [0, 23, 90])
def test_native_glyph_runs_repeated_render(aa, angle):
    from matplotlib import rc_context
    # Exercise grayscale and packed-monochrome glyphs, with rotated,
    # unicode, empty/space glyphs and mathtext rules.
    with rc_context({'text.antialiased': aa}):
        f = Figure(figsize=(4, 3), dpi=113)
        canvas = FigureCanvasAgg(f)
        f.text(.2, .3, ' AÅπ β  ', rotation=angle, fontsize=15)
        f.text(.6, .6, r'$\frac{a}{b}$', rotation=angle, fontsize=13)
        canvas.draw()
        before = np.array(canvas.buffer_rgba())
        canvas.draw()
        np.testing.assert_array_equal(np.array(canvas.buffer_rgba()), before)


def test_marker_pickle_and_transform_roundtrip():
    import pickle
    from matplotlib.markers import MarkerStyle
    m = MarkerStyle('o').rotated(deg=35).scaled(1.3, 0.6)
    n = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(n.get_path().vertices, m.get_path().vertices)
    np.testing.assert_array_equal(n.get_transform().get_matrix(),
                                  m.get_transform().get_matrix())
    n2 = MarkerStyle(n)
    np.testing.assert_array_equal(n2.get_path().vertices, m.get_path().vertices)
    np.testing.assert_array_equal(n2.get_transform().get_matrix(),
                                  m.get_transform().get_matrix())
