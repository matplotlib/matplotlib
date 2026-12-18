Consistent API for setting angular ticks in polar plots
-------------------------------------------------------

Previously, angular ticks in a polar plot could be set only using
`~.Axes.set_xticks`, whose name refers to the Cartesian x-coordinate,
while radial ticks had the dedicated method `~.PolarAxes.set_rticks`.
Angular ticks can now also be set with the new method
`~.PolarAxes.set_thetaticks`, which mirrors `~.PolarAxes.set_rticks`.
