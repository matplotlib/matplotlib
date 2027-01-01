Add a legend handler for FancyArrowPatch
----------------------------------------

Legend handles for FancyArrowPatch instances will now reflect the arrowstyle of
the instance in the legend by default.

.. plot::
   :include-source:
   :alt: Diagram showing three FancyArrowPatch stylings and their legend handles.

   import matplotlib.patches as mpatches

   fig, ax = plt.subplots()

   u, v = np.array([0, 0]), np.array([1, 1])
   # General options for all FancyArrowPatches
   fap_opts = {"linewidth": 1, "mutation_scale": 10}

   fwd = mpatches.FancyArrowPatch(
       u, v, connectionstyle="arc3,rad=0.2", color="b", linestyle="-",
       arrowstyle="-|>", label="forward", **fap_opts
   )
   rev = mpatches.FancyArrowPatch(
       v, u, connectionstyle="arc3,rad=0.2", color="g", linestyle="--",
       arrowstyle="->", label="reverse", **fap_opts
   )
   bidir = mpatches.FancyArrowPatch(
       u + 0.1, v - 0.1, color="r", arrowstyle="<->", label="bidirectional", **fap_opts
   )

   for p in (fwd, rev, bidir):
       ax.add_patch(p)
   ax.legend()
