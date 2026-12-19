Positioning figure-level titles and labels relative to the Axes
---------------------------------------------------------------
`.Figure.suptitle`, `.Figure.supxlabel` and `.Figure.supylabel` have a new
*relative_to* parameter. With ``relative_to='axes'``, the position along the
text (*x* for `~.Figure.suptitle` and `~.Figure.supxlabel`, *y* for
`~.Figure.supylabel`) is given as a fraction of the bounding box of the Axes
frames instead of the whole figure. By default, the text is thus centered on
the Axes. This is useful if the Axes are not centered in the figure, e.g.
because of wide tick labels or Axes labels on one side. Other positions are
possible as well, e.g. ``fig.supxlabel('time', x=0, ha='left',
relative_to='axes')`` aligns the label with the left edge of the Axes.

.. plot::
    :include-source: true
    :alt: A 2x2 grid of Axes with large tick labels on the left and bottom.
          The super x- and y-labels are centered on the Axes, not on the
          figure.

    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 2, layout='constrained')
    for ax in axs[:, 0]:
        ax.set_yticks([0, 1], ['low value', 'high value'])
    for ax in axs[1, :]:
        ax.set_xticks([0, 1], ['first', 'second'], rotation=90)
    fig.supxlabel('centered on the Axes', relative_to='axes')
    fig.supylabel('centered on the Axes', relative_to='axes')
