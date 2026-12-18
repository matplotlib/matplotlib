``bar_label`` supports custom horizontal and vertical alignment
---------------------------------------------------------------

`~.Axes.bar_label` now accepts *ha* and *va* keyword arguments to set the horizontal and
vertical alignment of the labels. When not given, the labels are automatically aligned
to the bars as before.

For example, ``ax.bar_label(bars, ha='left')`` aligns the left edge of each
label with its anchor while keeping automatic vertical alignment.

See :doc:`/gallery/lines_bars_and_markers/bar_label_demo` for examples of
placing labels inside vertical and horizontal bars.
