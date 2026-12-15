"""
.. _hatch_def:

=====================
Hatch style reference
=====================

Hatches can be added to most polygons in Matplotlib, including `~.Axes.bar`,
`~.Axes.fill_between`, `~.Axes.contourf`, and children of `~.patches.Polygon`.
They are currently supported in the PS, PDF, SVG, macosx, and Agg backends. The WX
and Cairo backends do not currently support hatching.

See also :doc:`/gallery/images_contours_and_fields/contourf_hatching` for
an example using `~.Axes.contourf`, and
:doc:`/gallery/shapes_and_collections/hatch_demo` for more usage examples.

"""
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle

fig, axs = plt.subplots(2, 6, layout='constrained', figsize=(7.7, 3.2))

hatches = ['/', '\\', '|', '-', '+', 'x', 'o', 'O', '.', '*', '_']


def hatches_plot(ax, h):
    ax.add_patch(Rectangle((0, 0), 2, 2, fill=False, hatch=h))
    ax.text(1, -0.5, f"' {h} '", size=15, ha="center")
    ax.axis('equal')
    ax.axis('off')

for ax, h in zip(axs.flat, hatches):
    hatches_plot(ax, h)
axs[-1, -1].axis('off')  # 11 hatches in 12 slots

# %%
# Hatching patterns can be repeated to increase the density.
#
# .. note::
#    In regular (non-raw) Python strings, backslashes must be escaped:
#    ``'\\\\'`` and ``r'\\'`` are both the two-character hatch ``\\``.
#    Forgetting this silently halves the density — ``'\\\\\\'`` is only a
#    triple hatch and thus sparser than ``'//////'``.

fig, axs = plt.subplots(2, 6, layout='constrained', figsize=(7.7, 3.2))

hatches = ['//', r'\\', '||', '--', '++', 'xx', 'oo', 'OO', '..', '**', '__']

for ax, h in zip(axs.flat, hatches):
    hatches_plot(ax, h)
axs[-1, -1].axis('off')  # 11 hatches in 12 slots

# %%
# Hatching patterns can be combined to create additional patterns.

fig, axs = plt.subplots(2, 6, layout='constrained', figsize=(7.7, 3.2))

hatches = ['/o', r'\|', '|*', r'\-', '+o', 'x*', 'o-', 'O|', 'O.', '*-',
           '_|', '_o']

for ax, h in zip(axs.flat, hatches):
    hatches_plot(ax, h)

# %%
#
# .. admonition:: References
#
#    The use of the following functions, methods, classes and modules is shown
#    in this example:
#
#    - `matplotlib.patches`
#    - `matplotlib.patches.Rectangle`
#    - `matplotlib.axes.Axes.add_patch`
#    - `matplotlib.axes.Axes.text`
#
# .. tags::
#
#    purpose: reference
