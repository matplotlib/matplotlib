Pie charts are now a single artist
----------------------------------

`.Axes.pie` now returns a `.Pie` artist instead of a ``PieContainer`` (which
is deprecated).  The `.Pie` collects the wedge patches, the optional shadow
patches and all labels as child artists, so the whole chart can be treated
as one object::

    pie = ax.pie([1, 2, 3], shadow=True)
    pie.remove()

Access the parts through ``Pie.wedges`` and `.Pie.texts`.  For backward
compatibility they are still listed in ``Axes.patches`` and ``Axes.texts``,
but this is deprecated.

Properties set on the `.Pie` apply to the whole chart:

- ``pie.set_visible(False)`` hides all of its parts.
- The zorder of the `.Pie` places the whole chart among the other artists of
  the Axes.  Within the chart, the parts are drawn in the order of their own
  zorder.
- ``pie.set_alpha(alpha)`` is multiplied with the alpha of each part.  As with
  `.Artist.set_alpha`, this replaces any alpha in the colors of the parts.
- The clip region of the `.Pie` is passed down to its parts, but each part
  keeps its own clip_on setting.  The parts are not clipped by default; to clip
  them, turn clipping on for the parts, e.g. ``wedgeprops={"clip_on": True}``.

`.Axes.legend` still shows one entry per wedge.
