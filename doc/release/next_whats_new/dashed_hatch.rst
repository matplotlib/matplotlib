Dashed hatch pattern
--------------------

A new hatch (``'_'``) draws short dashes, an alternative to ``'-'``.
You can repeat it for a more dense fill (``'__'``), similar to the other hatches. See
:doc:`/gallery/shapes_and_collections/hatch_style_reference` for all patterns.

.. plot::
    :include-source: true
    :alt: Three squares side by side: '-' fills the first square with continuous
        horizontal lines, '_' fills the second square with staggered rows of
        dashes, and '__' fills the third square with a more dense variation of the dashes.

    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axs = plt.subplots(1, 3, figsize=(6, 2), layout='constrained')
    for ax, hatch in zip(axs, ['-', '_', '__']):
        ax.add_patch(Rectangle((0, 0), 1, 1, hatch=hatch, fill=False))
        ax.set_title(repr(hatch))
        ax.set_axis_off()
