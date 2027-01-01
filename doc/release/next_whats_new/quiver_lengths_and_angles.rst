``Quiver.get_lengths_and_angles()``
-----------------------------------

`.Quiver` now provides `~.Quiver.get_lengths_and_angles`, returning the
unclipped resolved arrow lengths (in display pixels) and angles (in radians,
counter-clockwise from the positive display x-axis) as a snapshot for the
current figure DPI, axes size, and axes limits after applying *units*, *scale*,
*scale_units*, and *angles*. Masked entries are returned as ``nan``.

Note that drawn arrows can differ from the returned lengths for extreme values
(arrows longer than ``2**16`` width units are capped when drawn, and vectors
shorter than ``minlength`` width units are drawn as dots).
