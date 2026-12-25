import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import weakref

import numpy as np
import pytest

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib import animation
from matplotlib.animation import PillowWriter, FuncAnimation
from matplotlib.testing.decorators import check_figures_equal


@pytest.fixture()
def anim(request):
    """Create a simple animation (with options)."""
    fig, ax = plt.subplots()
    line, = ax.plot([], [])

    ax.set_xlim(0, 10)
    ax.set_ylim(-1, 1)

    def init():
        line.set_data([], [])
        return line,

    def animate(i):
        x = np.linspace(0, 10, 100)
        y = np.sin(x + i)
        line.set_data(x, y)
        return line,

    # "klass" can be passed to determine the class returned by the fixture
    kwargs = dict(getattr(request, 'param', {}))  # make a copy
    klass = kwargs.pop('klass', animation.FuncAnimation)
    if 'frames' not in kwargs:
        kwargs['frames'] = 5
    return klass(fig=fig, func=animate, init_func=init, **kwargs)


def test_invalid_writer():
    # Note, this triggers for Animation.save as well, but this is a lighter test.
    with pytest.raises(ValueError,
                       match=r"'pllow' is not a valid value for writer\. "
                             r"Did you mean: 'pillow'\?"):
        animation.writers['pllow']


class NullMovieWriter(animation.AbstractMovieWriter):
    """
    A minimal MovieWriter.  It doesn't actually write anything.
    It just saves the arguments that were given to the setup() and
    grab_frame() methods as attributes, and counts how many times
    grab_frame() is called.

    This class doesn't have an __init__ method with the appropriate
    signature, and it doesn't define an isAvailable() method, so
    it cannot be added to the 'writers' registry.
    """

    def setup(self, fig, outfile, dpi, *args, **kwargs):
        self.fig = fig
        self.outfile = outfile
        self.dpi = dpi
        self.args = args
        self.kwargs = kwargs
        self._count = 0

    def grab_frame(self, **savefig_kwargs):
        from matplotlib.animation import _validate_grabframe_kwargs
        _validate_grabframe_kwargs(savefig_kwargs)
        self.savefig_kwargs = savefig_kwargs
        self._count += 1

    def finish(self):
        pass


class RecordingEventSource:
    """A minimal event source that records start and stop calls."""

    def __init__(self):
        self.callbacks = []
        self.interval = 200
        self.start_count = 0
        self.stop_count = 0
        self.running = False

    def add_callback(self, callback):
        self.callbacks.append(callback)

    def remove_callback(self, callback):
        self.callbacks.remove(callback)

    def start(self):
        self.start_count += 1
        self.running = True

    def stop(self):
        self.stop_count += 1
        self.running = False

    def fire(self):
        for callback in self.callbacks.copy():
            if callback() is False:
                self.remove_callback(callback)


def _color_animation(event_source, *, autostart=True, blit=False):
    fig, ax = plt.subplots(figsize=(1, 1), dpi=20)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    patch = plt.Rectangle((0, 0), 1, 1, facecolor='black')
    ax.add_patch(patch)

    def animate(frame):
        patch.set_facecolor(['red', 'blue', 'green'][frame])
        return patch,

    anim = FuncAnimation(
        fig, animate, frames=range(3), blit=blit, cache_frame_data=False,
        event_source=event_source, autostart=autostart)
    return fig, anim


def _center_pixel(fig):
    pixels = np.asarray(fig.canvas.buffer_rgba())
    height, width = pixels.shape[:2]
    return pixels[height // 2, width // 2]


def test_animation_autostart_is_keyword_only():
    with pytest.raises(TypeError):
        animation.Animation(None, None, False, False)


@pytest.mark.parametrize('blit', [False, True])
def test_autostart_false(blit):
    event_source = RecordingEventSource()
    fig, anim = _color_animation(event_source, autostart=False, blit=blit)

    fig.canvas.draw()
    np.testing.assert_array_equal(_center_pixel(fig), [255, 0, 0, 255])
    assert event_source.start_count == 0

    event_source.fire()
    fig.canvas.draw()
    np.testing.assert_array_equal(_center_pixel(fig), [255, 0, 0, 255])


@pytest.mark.parametrize('blit', [False, True])
def test_pause_before_first_draw(blit):
    event_source = RecordingEventSource()
    fig, anim = _color_animation(event_source, blit=blit)
    anim.pause()

    event_source.start()
    event_source.fire()
    fig.canvas.draw()
    np.testing.assert_array_equal(_center_pixel(fig), [255, 0, 0, 255])
    if blit:
        assert all(not artist.get_animated()
                   for artist in anim._drawn_artists)
    event_source.start()
    assert event_source.running
    event_source.fire()
    fig.canvas.draw()
    np.testing.assert_array_equal(_center_pixel(fig), [255, 0, 0, 255])


@pytest.mark.parametrize('blit', [False, True])
def test_pause_resume_before_first_draw(blit):
    event_source = RecordingEventSource()
    fig, anim = _color_animation(event_source, blit=blit)
    anim.pause()
    anim.resume()

    assert event_source.start_count == 0
    fig.canvas.draw()
    assert event_source.start_count == 1
    event_source.fire()
    event_source.fire()
    np.testing.assert_array_equal(_center_pixel(fig), [0, 0, 255, 255])


@pytest.mark.parametrize('blit', [False, True])
def test_repeated_pause_resume(blit):
    event_source = RecordingEventSource()
    fig, anim = _color_animation(event_source, blit=blit)
    fig.canvas.draw()
    event_source.fire()
    np.testing.assert_array_equal(_center_pixel(fig), [255, 0, 0, 255])

    anim.pause()
    event_source.fire()
    np.testing.assert_array_equal(_center_pixel(fig), [255, 0, 0, 255])

    anim.resume()
    event_source.fire()
    np.testing.assert_array_equal(_center_pixel(fig), [0, 0, 255, 255])
    anim.pause()
    event_source.fire()
    np.testing.assert_array_equal(_center_pixel(fig), [0, 0, 255, 255])

    anim.resume()
    event_source.fire()
    np.testing.assert_array_equal(_center_pixel(fig), [0, 128, 0, 255])


@pytest.mark.parametrize('blit', [False, True])
def test_resume_after_autostart_false(blit):
    event_source = RecordingEventSource()
    fig, anim = _color_animation(event_source, autostart=False, blit=blit)

    fig.canvas.draw()
    np.testing.assert_array_equal(_center_pixel(fig), [255, 0, 0, 255])
    anim.resume()

    assert event_source.start_count == 1
    assert event_source.running
    event_source.fire()
    event_source.fire()
    np.testing.assert_array_equal(_center_pixel(fig), [0, 0, 255, 255])


@pytest.mark.parametrize('blit', [False, True])
def test_autostart_false_with_init_func(blit):
    event_source = RecordingEventSource()
    fig, ax = plt.subplots(figsize=(1, 1), dpi=20)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    patch = plt.Rectangle((0, 0), 1, 1, facecolor='black')
    ax.add_patch(patch)

    def init():
        patch.set_facecolor('black')
        return patch,

    def animate(frame):
        patch.set_facecolor(['red', 'blue', 'green'][frame])
        return patch,

    anim = FuncAnimation(
        fig, animate, frames=range(3), init_func=init, blit=blit,
        cache_frame_data=False, event_source=event_source, autostart=False)

    fig.canvas.draw()
    np.testing.assert_array_equal(_center_pixel(fig), [0, 0, 0, 255])
    assert event_source.start_count == 0

    anim.resume()
    event_source.fire()
    np.testing.assert_array_equal(_center_pixel(fig), [255, 0, 0, 255])
    event_source.fire()
    np.testing.assert_array_equal(_center_pixel(fig), [0, 0, 255, 255])


@pytest.mark.parametrize('blit', [False, True])
def test_artist_animation_autostart_false(blit):
    event_source = RecordingEventSource()
    fig, ax = plt.subplots(figsize=(1, 1), dpi=20)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    red = plt.Rectangle((0, 0), 1, 1, facecolor='red')
    blue = plt.Rectangle((0, 0), 1, 1, facecolor='blue')
    ax.add_patch(red)
    ax.add_patch(blue)
    anim = animation.ArtistAnimation(
        fig, [(red,), (blue,)], blit=blit, event_source=event_source,
        autostart=False)

    fig.canvas.draw()
    np.testing.assert_array_equal(_center_pixel(fig), [255, 0, 0, 255])
    assert event_source.start_count == 0
    event_source.fire()
    np.testing.assert_array_equal(_center_pixel(fig), [255, 0, 0, 255])


def test_func_animation_resume_blit_does_not_leave_ghost():
    event_source = RecordingEventSource()
    fig, ax = plt.subplots(figsize=(2, 1), dpi=20)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ax.set_position([0, 0, 1, 1])
    patch = plt.Rectangle((0.1, 0.3), 0.2, 0.4, facecolor='red')
    ax.add_patch(patch)

    def animate(frame):
        patch.set_x([0.1, 0.7][frame])
        return patch,

    anim = FuncAnimation(
        fig, animate, frames=[0, 1], repeat=False, blit=True,
        cache_frame_data=False, event_source=event_source, autostart=False)

    fig.canvas.draw()
    anim.resume()
    for _ in range(4):
        event_source.fire()

    pixels = np.asarray(fig.canvas.buffer_rgba())
    red = np.all(pixels[:, :, :3] == [255, 0, 0], axis=-1)

    def red_at(point):
        x, y = np.round(ax.transData.transform(point)).astype(int)
        return red[pixels.shape[0] - y - 1, x]

    assert not red_at((0.2, 0.5))
    assert red_at((0.8, 0.5))


def test_pause_is_per_animation_with_shared_event_source():
    event_source = RecordingEventSource()
    fig1, anim1 = _color_animation(event_source)
    fig2, _ = _color_animation(event_source)
    fig1.canvas.draw()
    fig2.canvas.draw()
    event_source.fire()
    stops_before_pause = event_source.stop_count

    anim1.pause()
    assert event_source.stop_count == stops_before_pause
    assert event_source.running
    event_source.fire()

    np.testing.assert_array_equal(_center_pixel(fig1), [255, 0, 0, 255])
    np.testing.assert_array_equal(_center_pixel(fig2), [0, 0, 255, 255])


def test_pause_is_per_animation_with_shared_blitting_event_source():
    event_source = RecordingEventSource()
    fig1, anim1 = _color_animation(event_source, blit=True)
    fig2, _ = _color_animation(event_source, blit=True)
    fig1.canvas.draw()
    fig2.canvas.draw()
    event_source.fire()
    event_source.fire()
    stops_before_pause = event_source.stop_count

    anim1.pause()
    event_source.fire()

    assert event_source.running
    assert event_source.stop_count == stops_before_pause
    np.testing.assert_array_equal(_center_pixel(fig1), [0, 0, 255, 255])
    np.testing.assert_array_equal(_center_pixel(fig2), [0, 128, 0, 255])


def test_closing_animation_does_not_stop_shared_event_source():
    event_source = RecordingEventSource()
    fig1, anim1 = _color_animation(event_source)
    fig2, _ = _color_animation(event_source)
    fig1.canvas.draw()
    fig2.canvas.draw()

    fig1.canvas.callbacks.process('close_event', None)
    event_source.fire()
    event_source.fire()

    np.testing.assert_array_equal(_center_pixel(fig2), [0, 0, 255, 255])
    assert anim1._step not in event_source.callbacks
    starts_before_resume = event_source.start_count
    anim1.resume()
    assert event_source.start_count == starts_before_resume


def test_resize_while_paused_does_not_restart_animation():
    event_source = RecordingEventSource()
    fig, anim = _color_animation(event_source, blit=True)
    fig.canvas.draw()
    anim.pause()
    starts_before_resize = event_source.start_count

    fig.canvas.callbacks.process('resize_event', None)
    fig.canvas.draw()

    assert event_source.start_count == starts_before_resize
    np.testing.assert_array_equal(_center_pixel(fig), [255, 0, 0, 255])


def test_resize_while_playing_restarts_blitted_animation():
    event_source = RecordingEventSource()
    fig, anim = _color_animation(event_source, blit=True)
    fig.canvas.draw()
    event_source.fire()
    event_source.fire()
    starts_before_resize = event_source.start_count

    fig.canvas.callbacks.process('resize_event', None)
    fig.canvas.draw()

    assert event_source.start_count > starts_before_resize
    assert event_source.running
    event_source.fire()
    np.testing.assert_array_equal(_center_pixel(fig), [0, 128, 0, 255])


def test_resize_while_paused_without_blitting_keeps_last_frame():
    event_source = RecordingEventSource()
    fig, anim = _color_animation(event_source)
    fig.canvas.draw()
    event_source.fire()
    event_source.fire()
    anim.pause()
    starts_before_resize = event_source.start_count

    fig.canvas.callbacks.process('resize_event', None)
    fig.canvas.draw()

    assert event_source.start_count == starts_before_resize
    np.testing.assert_array_equal(_center_pixel(fig), [0, 0, 255, 255])


def test_artist_animation_blit_remains_visible_after_resize_while_paused():
    event_source = RecordingEventSource()
    fig, ax = plt.subplots(figsize=(1, 1), dpi=20)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    red = plt.Rectangle((0, 0), 1, 1, facecolor='red')
    blue = plt.Rectangle((0, 0), 1, 1, facecolor='blue')
    ax.add_patch(red)
    ax.add_patch(blue)
    animation.ArtistAnimation(
        fig, [(red,), (blue,)], blit=True, event_source=event_source,
        autostart=False)

    fig.canvas.draw()
    before_resize = np.asarray(fig.canvas.buffer_rgba())
    assert np.any(np.all(before_resize[:, :, :3] == [255, 0, 0], axis=-1))

    fig.canvas.callbacks.process('resize_event', None)
    fig.canvas.draw()

    after_resize = np.asarray(fig.canvas.buffer_rgba())
    assert np.any(np.all(after_resize[:, :, :3] == [255, 0, 0], axis=-1))


def test_blit_unsupported_canvas_uses_autostart_pause_behavior(monkeypatch):
    event_source = RecordingEventSource()
    fig, ax = plt.subplots(figsize=(1, 1), dpi=20)
    monkeypatch.setattr(fig.canvas, 'supports_blit', False)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    patch = plt.Rectangle((0, 0), 1, 1, facecolor='black')
    ax.add_patch(patch)

    def animate(frame):
        patch.set_facecolor(['red', 'blue', 'green'][frame])
        return patch,

    anim = FuncAnimation(
        fig, animate, frames=range(3), blit=True, cache_frame_data=False,
        event_source=event_source, autostart=False)

    fig.canvas.draw()
    np.testing.assert_array_equal(_center_pixel(fig), [255, 0, 0, 255])
    assert event_source.start_count == 0
    event_source.fire()
    np.testing.assert_array_equal(_center_pixel(fig), [255, 0, 0, 255])

    anim.resume()
    event_source.fire()
    event_source.fire()
    np.testing.assert_array_equal(_center_pixel(fig), [0, 0, 255, 255])


@pytest.mark.parametrize('anim', [dict(), dict(autostart=False)],
                         indirect=['anim'])
def test_null_movie_writer(anim):
    # Test running an animation with NullMovieWriter.
    plt.rcParams["savefig.facecolor"] = "auto"
    filename = "unused.null"
    dpi = 50
    savefig_kwargs = dict(foo=0)
    writer_setup_kwargs = dict(bar=1)
    writer = NullMovieWriter()

    anim.save(filename, dpi=dpi, writer=writer,
              savefig_kwargs=savefig_kwargs,
              writer_setup_kwargs=writer_setup_kwargs)

    assert writer.fig == plt.figure(1)  # The figure used by anim fixture
    assert writer.outfile == filename
    assert writer.dpi == dpi
    assert writer.args == ()
    assert writer.kwargs == writer_setup_kwargs
    # we enrich the savefig kwargs to ensure we composite transparent
    # output to an opaque background
    for k, v in savefig_kwargs.items():
        assert writer.savefig_kwargs[k] == v
    assert writer._count == anim._save_count


def test_to_jshtml_with_autostart_false_writes_all_frames(monkeypatch):
    event_source = RecordingEventSource()
    fig, anim = _color_animation(event_source, autostart=False)

    class CountingHTMLWriter(animation.HTMLWriter):
        instance = None

        def setup(self, *args, **kwargs):
            super().setup(*args, **kwargs)
            type(self).instance = self

    monkeypatch.setattr(animation, 'HTMLWriter', CountingHTMLWriter)
    html = anim.to_jshtml()

    assert 'frames[2]' in html
    assert len(CountingHTMLWriter.instance._saved_frames) == 3
    assert event_source.start_count == 0


def test_to_html5_video_with_autostart_false_writes_all_frames():
    event_source = RecordingEventSource()
    fig, anim = _color_animation(event_source, autostart=False)

    class CountingVideoWriter(NullMovieWriter):
        instance = None

        def setup(self, *args, **kwargs):
            super().setup(*args, **kwargs)
            type(self).instance = self

        def finish(self):
            Path(self.outfile).write_bytes(b'test video')

    html = anim.to_html5_video(_writer_cls=CountingVideoWriter)

    assert '<video ' in html
    assert CountingVideoWriter.instance._count == 3
    assert event_source.start_count == 0


def test_frame_size():
    # Test that the frame size is the canvas size and not the figure size
    fig = plt.figure(figsize=(1, 2.03), dpi=100)
    assert fig.bbox.height < 203  # due to floating-point precision
    assert fig.canvas.get_width_height() == (100, 203)

    anim = animation.FuncAnimation(fig, lambda frame: tuple(), frames=1)
    writer = NullMovieWriter()
    anim.save("unused.null", dpi=100, writer=writer)

    assert writer.frame_size == fig.canvas.get_width_height()


@pytest.mark.parametrize('anim', [dict(klass=dict)], indirect=['anim'])
def test_animation_delete(anim):
    if platform.python_implementation() == 'PyPy':
        # Something in the test setup fixture lingers around into the test and
        # breaks pytest.warns on PyPy. This garbage collection fixes it.
        # https://foss.heptapod.net/pypy/pypy/-/issues/3536
        np.testing.break_cycles()
    anim = animation.FuncAnimation(**anim)
    with pytest.warns(Warning, match='Animation was deleted'):
        del anim
        np.testing.break_cycles()


def test_movie_writer_dpi_default():
    class DummyMovieWriter(animation.MovieWriter):
        def _run(self):
            pass

    # Test setting up movie writer with figure.dpi default.
    fig = plt.figure()

    filename = "unused.null"
    fps = 5
    codec = "unused"
    bitrate = 1
    extra_args = ["unused"]

    writer = DummyMovieWriter(fps, codec, bitrate, extra_args)
    writer.setup(fig, filename)
    assert writer.dpi == fig.dpi


def test_movie_writer_args_not_implemented():
    # MovieWriter._args is a placeholder that subclasses must override; it
    # must *raise* NotImplementedError rather than merely returning it, so a
    # subclass that forgets to override it fails loudly instead of passing an
    # exception instance on as if it were the command-line arguments.
    class IncorrectMovieWriter(animation.MovieWriter):
        pass

    writer = IncorrectMovieWriter()
    with pytest.raises(NotImplementedError,
                       match="args needs to be implemented by subclass"):
        writer._args()


@animation.writers.register('null')
class RegisteredNullMovieWriter(NullMovieWriter):

    # To be able to add NullMovieWriter to the 'writers' registry,
    # we must define an __init__ method with a specific signature,
    # and we must define the class method isAvailable().
    # (These methods are not actually required to use an instance
    # of this class as the 'writer' argument of Animation.save().)

    def __init__(self, fps=None, codec=None, bitrate=None,
                 extra_args=None, metadata=None):
        pass

    @classmethod
    def isAvailable(cls):
        return True


WRITER_OUTPUT = [
    ('ffmpeg', 'movie.mp4'),
    ('ffmpeg_file', 'movie.mp4'),
    ('imagemagick', 'movie.gif'),
    ('imagemagick_file', 'movie.gif'),
    ('pillow', 'movie.gif'),
    ('html', 'movie.html'),
    ('null', 'movie.null')
]


def gen_writers():
    for writer, output in WRITER_OUTPUT:
        if not animation.writers.is_available(writer):
            mark = pytest.mark.skip(f"writer '{writer}' not available on this system")
            yield pytest.param(writer, None, output, marks=[mark])
            yield pytest.param(writer, None, Path(output), marks=[mark])
            continue

        writer_class = animation.writers[writer]
        for frame_format in getattr(writer_class, 'supported_formats', [None]):
            yield writer, frame_format, output
            yield writer, frame_format, Path(output)


# Smoke test for saving animations.  In the future, we should probably
# design more sophisticated tests which compare resulting frames a-la
# matplotlib.testing.image_comparison
@pytest.mark.parametrize('writer, frame_format, output', list(gen_writers()))
@pytest.mark.parametrize('anim', [dict(klass=dict)], indirect=['anim'])
def test_save_animation_smoketest(tmp_path, writer, frame_format, output, anim):
    if frame_format is not None:
        plt.rcParams["animation.frame_format"] = frame_format
    anim = animation.FuncAnimation(**anim)
    dpi = None
    codec = None
    if writer == 'ffmpeg':
        # Issue #8253
        anim._fig.set_size_inches((10.85, 9.21))
        dpi = 100.
        codec = 'h264'

    setup_kwargs = {}
    if writer.endswith('_file'):
        assert len([*tmp_path.glob('example*')]) == 0
        # Test that writer_setup_kwargs is passed to `MovieFileWriter.setup` so that the
        # automatic temporary directory isn't used.
        setup_kwargs['frame_prefix'] = str(tmp_path / 'example')

    anim.save(tmp_path / output, bitrate=500, codec=codec, dpi=dpi, fps=30,
              writer=writer, writer_setup_kwargs=setup_kwargs)

    if writer.endswith('_file'):
        assert len([*tmp_path.glob('example*')]) == anim._save_count

    del anim


@pytest.mark.parametrize('writer, frame_format, output', list(gen_writers()))
def test_grabframe(tmp_path, writer, frame_format, output):
    WriterClass = animation.writers[writer]

    if frame_format is not None:
        plt.rcParams["animation.frame_format"] = frame_format

    fig, ax = plt.subplots()

    dpi = None
    codec = None
    if writer == 'ffmpeg':
        # Issue #8253
        fig.set_size_inches((10.85, 9.21))
        dpi = 100.
        codec = 'h264'

    test_writer = WriterClass()
    with test_writer.saving(fig, tmp_path / output, dpi):
        # smoke test it works
        test_writer.grab_frame()
        for k in {'dpi', 'bbox_inches', 'format'}:
            with pytest.raises(
                    TypeError,
                    match=f"grab_frame got an unexpected keyword argument {k!r}"):
                test_writer.grab_frame(**{k: object()})


@pytest.mark.parametrize('writer', [
    pytest.param(
        'ffmpeg', marks=pytest.mark.skipif(
            not animation.FFMpegWriter.isAvailable(),
            reason='Requires FFMpeg')),
    pytest.param(
        'imagemagick', marks=pytest.mark.skipif(
            not animation.ImageMagickWriter.isAvailable(),
            reason='Requires ImageMagick')),
])
@pytest.mark.parametrize('html, want', [
    ('none', None),
    ('html5', '<video width'),
    ('jshtml', '<script ')
])
@pytest.mark.parametrize('anim', [dict(klass=dict)], indirect=['anim'])
def test_animation_repr_html(writer, html, want, anim):
    if platform.python_implementation() == 'PyPy':
        # Something in the test setup fixture lingers around into the test and
        # breaks pytest.warns on PyPy. This garbage collection fixes it.
        # https://foss.heptapod.net/pypy/pypy/-/issues/3536
        np.testing.break_cycles()
    if (writer == 'imagemagick' and html == 'html5'
            # ImageMagick delegates to ffmpeg for this format.
            and not animation.FFMpegWriter.isAvailable()):
        pytest.skip('Requires FFMpeg')
    # create here rather than in the fixture otherwise we get __del__ warnings
    # about producing no output
    anim = animation.FuncAnimation(**anim)
    with plt.rc_context({'animation.writer': writer,
                         'animation.html': html}):
        html = anim._repr_html_()
    if want is None:
        assert html is None
        with pytest.warns(UserWarning):
            del anim  # Animation was never run, so will warn on cleanup.
            np.testing.break_cycles()
    else:
        assert want in html


@pytest.mark.parametrize('writer, want', [
    pytest.param(
        'ffmpeg', '<video width',
        marks=pytest.mark.skipif(not animation.FFMpegWriter.isAvailable(),
                                 reason='Requires FFMpeg')),
    pytest.param('jshtml', '<script '),
])
@pytest.mark.parametrize('anim', [{}], indirect=['anim'])
def test_animation_repr_html_auto(writer, want, anim, monkeypatch):
    monkeypatch.setattr('matplotlib.animation.writers.is_available',
                        lambda name: name == writer)
    with plt.rc_context({'animation.html': 'auto'}):
        html = anim._repr_html_()
    assert want in html


@pytest.mark.parametrize(
    'anim',
    [{'save_count': 10, 'frames': iter(range(5))}],
    indirect=['anim']
)
def test_no_length_frames(anim):
    anim.save('unused.null', writer=NullMovieWriter())


@pytest.mark.skipif(sys.platform == 'emscripten',
                    reason='emscripten does not support subprocesses')
def test_movie_writer_registry():
    assert len(animation.writers._registered) > 0
    mpl.rcParams['animation.ffmpeg_path'] = "not_available_ever_xxxx"
    assert not animation.writers.is_available("ffmpeg")
    # something guaranteed to be available in path and exits immediately
    bin = "true" if sys.platform != 'win32' else "where"
    mpl.rcParams['animation.ffmpeg_path'] = bin
    assert animation.writers.is_available("ffmpeg")


@pytest.mark.parametrize(
    "method_name",
    [pytest.param("to_html5_video", marks=pytest.mark.skipif(
        not animation.writers.is_available(mpl.rcParams["animation.writer"]),
        reason="animation writer not installed")),
     "to_jshtml"])
@pytest.mark.parametrize('anim', [dict(frames=1)], indirect=['anim'])
def test_embed_limit(method_name, caplog, anim):
    caplog.set_level("WARNING")
    with mpl.rc_context({"animation.embed_limit": 1e-6}):  # ~1 byte.
        getattr(anim, method_name)()
    assert len(caplog.records) == 1
    record, = caplog.records
    assert (record.name == "matplotlib.animation"
            and record.levelname == "WARNING")


@pytest.mark.skipif(sys.platform == 'emscripten',
                    reason='emscripten does not support subprocesses')
@pytest.mark.skipif(shutil.which("/bin/sh") is None, reason="requires a POSIX OS")
def test_failing_ffmpeg(tmp_path, monkeypatch, anim):
    """
    Test that we correctly raise a CalledProcessError when ffmpeg fails.

    To do so, mock ffmpeg using a simple executable shell script that
    succeeds when called with no arguments (so that it gets registered by
    `isAvailable`), but fails otherwise, and add it to the $PATH.
    """
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    exe_path = tmp_path / "ffmpeg"
    exe_path.write_bytes(b"#!/bin/sh\n[[ $@ -eq 0 ]]\n")
    os.chmod(exe_path, 0o755)
    with pytest.raises(subprocess.CalledProcessError):
        anim.save("test.mpeg")


@pytest.mark.parametrize("cache_frame_data", [False, True])
def test_funcanimation_cache_frame_data(cache_frame_data):
    fig, ax = plt.subplots()
    line, = ax.plot([], [])

    class Frame(dict):
        # this subclassing enables to use weakref.ref()
        pass

    def init():
        line.set_data([], [])
        return line,

    def animate(frame):
        line.set_data(frame['x'], frame['y'])
        return line,

    frames_generated = []

    def frames_generator():
        for _ in range(5):
            x = np.linspace(0, 10, 100)
            y = np.random.rand(100)

            frame = Frame(x=x, y=y)

            # collect weak references to frames
            # to validate their references later
            frames_generated.append(weakref.ref(frame))

            yield frame

    MAX_FRAMES = 100
    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                   frames=frames_generator,
                                   cache_frame_data=cache_frame_data,
                                   save_count=MAX_FRAMES)

    writer = NullMovieWriter()
    anim.save('unused.null', writer=writer)
    assert len(frames_generated) == 5
    np.testing.break_cycles()
    for f in frames_generated:
        # If cache_frame_data is True, then the weakref should be alive;
        # if cache_frame_data is False, then the weakref should be dead (None).
        assert (f() is None) != cache_frame_data


@pytest.mark.parametrize('return_value', [
    # User forgot to return (returns None).
    None,
    # User returned a string.
    'string',
    # User returned an int.
    1,
    # User returns a sequence of other objects, e.g., string instead of Artist.
    ('string', ),
    # User forgot to return a sequence (handled in `animate` below.)
    'artist',
])
def test_draw_frame(return_value):
    # test _draw_frame method

    fig, ax = plt.subplots()
    line, = ax.plot([])

    def animate(i):
        # general update func
        line.set_data([0, 1], [0, i])
        if return_value == 'artist':
            # *not* a sequence
            return line
        else:
            return return_value

    with pytest.raises(RuntimeError):
        animation.FuncAnimation(
            fig, animate, blit=True, cache_frame_data=False
        )


def test_exhausted_animation(tmp_path):
    fig, ax = plt.subplots()

    def update(frame):
        return []

    anim = animation.FuncAnimation(
        fig, update, frames=iter(range(10)), repeat=False,
        cache_frame_data=False
    )

    anim.save(tmp_path / "test.gif", writer='pillow')

    with pytest.warns(UserWarning, match="exhausted"):
        anim._start()


def test_no_frame_warning():
    fig, ax = plt.subplots()

    def update(frame):
        return []

    anim = animation.FuncAnimation(
        fig, update, frames=[], repeat=False,
        cache_frame_data=False
    )

    with pytest.warns(UserWarning, match="exhausted"):
        anim._start()


@check_figures_equal()
def test_animation_frame(tmp_path, fig_test, fig_ref):
    # Test the expected image after iterating through a few frames
    # we save the animation to get the iteration because we are not
    # in an interactive framework.
    ax = fig_test.add_subplot()
    ax.set_xlim(0, 2 * np.pi)
    ax.set_ylim(-1, 1)
    x = np.linspace(0, 2 * np.pi, 100)
    line, = ax.plot([], [])

    def init():
        line.set_data([], [])
        return line,

    def animate(i):
        line.set_data(x, np.sin(x + i / 100))
        return line,

    anim = animation.FuncAnimation(
        fig_test, animate, init_func=init, frames=5,
        blit=True, repeat=False)
    anim.save(tmp_path / "test.gif")

    # Reference figure without animation
    ax = fig_ref.add_subplot()
    ax.set_xlim(0, 2 * np.pi)
    ax.set_ylim(-1, 1)

    # 5th frame's data
    ax.plot(x, np.sin(x + 4 / 100))


@pytest.mark.parametrize('anim', [dict(klass=dict)], indirect=['anim'])
def test_save_count_override_warnings_has_length(anim):

    save_count = 5
    frames = list(range(2))
    match_target = (
        f'You passed in an explicit {save_count=} '
        "which is being ignored in favor of "
        f"{len(frames)=}."
    )

    with pytest.warns(UserWarning, match=re.escape(match_target)):
        anim = animation.FuncAnimation(
            **{**anim, 'frames': frames, 'save_count': save_count}
        )
    assert anim._save_count == len(frames)
    anim._init_draw()


@pytest.mark.parametrize('anim', [dict(klass=dict)], indirect=['anim'])
def test_save_count_override_warnings_scaler(anim):
    save_count = 5
    frames = 7
    match_target = (
        f'You passed in an explicit {save_count=} ' +
        "which is being ignored in favor of " +
        f"{frames=}."
    )

    with pytest.warns(UserWarning, match=re.escape(match_target)):
        anim = animation.FuncAnimation(
            **{**anim, 'frames': frames, 'save_count': save_count}
        )

    assert anim._save_count == frames
    anim._init_draw()


@pytest.mark.parametrize('anim', [dict(klass=dict)], indirect=['anim'])
def test_disable_cache_warning(anim):
    cache_frame_data = True
    frames = iter(range(5))
    match_target = (
        f"{frames=!r} which we can infer the length of, "
        "did not pass an explicit *save_count* "
        f"and passed {cache_frame_data=}.  To avoid a possibly "
        "unbounded cache, frame data caching has been disabled. "
        "To suppress this warning either pass "
        "`cache_frame_data=False` or `save_count=MAX_FRAMES`."
    )
    with pytest.warns(UserWarning, match=re.escape(match_target)):
        anim = animation.FuncAnimation(
            **{**anim, 'cache_frame_data': cache_frame_data, 'frames': frames}
        )
    assert anim._cache_frame_data is False
    anim._init_draw()


def test_movie_writer_invalid_path(anim):
    if sys.platform == "win32":
        match_str = r"\[WinError 3] .*\\\\foo\\\\bar\\\\aardvark'"
    elif sys.platform == "emscripten":
        match_str = r"\[Errno 44] .*'/foo"
    else:
        match_str = r"\[Errno 2] .*'/foo"
    with pytest.raises(FileNotFoundError, match=match_str):
        anim.save("/foo/bar/aardvark/thiscannotreallyexist.mp4",
                  writer=animation.FFMpegFileWriter())


def test_animation_with_transparency():
    """Test animation exhaustion with transparency using PillowWriter directly"""
    fig, ax = plt.subplots()
    rect = plt.Rectangle((0, 0), 1, 1, color='red', alpha=0.5)
    ax.add_patch(rect)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    writer = PillowWriter(fps=30)
    writer.setup(fig, 'unused.gif', dpi=100)
    writer.grab_frame(transparent=True)
    frame = writer._frames[-1]
    # Check that the alpha channel is not 255, so frame has transparency
    assert frame.getextrema()[3][0] < 255
    plt.close(fig)


def test_event_source_stops_leaves_event():
    """
    Added for issue #30622

    Tests that animations now stop the event source
    on animation completion.
    """
    fig, ax = plt.subplots()
    anim = FuncAnimation(fig, lambda f: [], frames=3, repeat=False)
    anim._start()
    while anim._step():
        pass  # goes through all 3 steps
    assert anim.event_source is not None


def test_event_source_stops_early_leaves_event():
    """
    Added for issue #30622

    Tests that animations now stop the event source instead
    of destroying it on animation early stop.
    """
    fig, ax = plt.subplots()
    anim = FuncAnimation(fig, lambda f: [], frames=3)
    anim._start()
    # plt.close(fig) is needed here because, without it, stop
    # is not called. So, event_source would still be not None
    # and that is not the behaviour we are exercising.
    plt.close(fig)
    assert anim.event_source is not None
