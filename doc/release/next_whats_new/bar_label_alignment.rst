Custom alignment for ``bar_label``
----------------------------------

`~.Axes.bar_label` (and `~.pyplot.bar_label`) now accept *ha* /
*horizontalalignment* and *va* / *verticalalignment* keyword arguments to
override the automatic label alignment. When either alignment parameter is
omitted, its automatic alignment behavior is preserved.

.. code-block:: python

    fig, ax = plt.subplots()
    bars = ax.bar(["A", "B", "C"], [3, 5, 4])
    ax.bar_label(bars, ha="left", va="top")
