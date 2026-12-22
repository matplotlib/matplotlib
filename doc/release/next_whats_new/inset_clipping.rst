Inset indicator clipping
------------------------

:class:`~matplotlib.inset.InsetIndicator` now allows for different clipping
(``clip_on`` values) for its ``rectangle`` and ``connectors`` components. This
can be used, for instance, to indicate an inset spanning over broken axes (see
:doc:`/gallery/subplots_axes_and_figures/broken_axis_inset.py`).

.. plot:: gallery/subplots_axes_and_figures/broken_axis_inset.py
