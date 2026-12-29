.. _tutorials:
.. _user_guide_tutorials:

Tutorials
=========

The :ref:`User guide <users-guide-index>` is the main way to learn Matplotlib.
The tutorials on this page are a small set of supplementary walkthroughs. They are
not a course, and you do not need to read them first, or in order.

.. grid:: 1 1 2 2
    :gutter: 3

    .. grid-item-card:: New to Matplotlib? Start here
        :link: quick_start
        :link-type: ref

        .. image:: /users/explain/images/sphx_glr_quick_start_001.png
            :height: 220px
            :align: center
            :alt: A simple line plot.

        **Quick start guide**: make your first plots and learn the basic concepts.

    .. grid-item-card:: Learn Matplotlib in depth
        :link: users-guide-index
        :link-type: ref

        .. image:: /_static/anatomy.png
            :height: 220px
            :align: center
            :alt: A figure with its parts labeled, such as title, legend, and axis.

        **User guide**: figures, axes, artists, colors, text, animations, and more.

Looking for something to copy and adapt? Browse the
:doc:`plot types </plot_types/index>` or the :ref:`examples <examples-index>`.

Tutorials
---------

Build one plot from raw data to a customized, saved figure, then learn ways to write
shorter plotting code:

.. minigallery::
   ../galleries/tutorials/lifecycle.py
   ../galleries/tutorials/coding_shortcuts.py

These cover narrower topics: how the objects that make up a figure fit together (for
readers who already know the basics), loading and displaying image data, and plotting
in a MATLAB-like style with ``plt.plot(...)``. The pyplot tutorial is useful for
understanding existing code written in that style; if you are starting out, read the
:ref:`quick_start` instead.

.. minigallery::
   ../galleries/tutorials/artists.py
   ../galleries/tutorials/images.py
   ../galleries/tutorials/pyplot.py

.. toctree::
   :hidden:

   /tutorials/lifecycle
   /tutorials/coding_shortcuts
   /tutorials/artists
   /tutorials/images
   /tutorials/pyplot

.. only:: html

  .. container:: sphx-glr-footer sphx-glr-footer-gallery

    .. container:: sphx-glr-download sphx-glr-download-python

      :download:`Download all examples in Python source code: tutorials_python.zip </tutorials/tutorials_python.zip>`

    .. container:: sphx-glr-download sphx-glr-download-jupyter

      :download:`Download all examples in Jupyter notebooks: tutorials_jupyter.zip </tutorials/tutorials_jupyter.zip>`
