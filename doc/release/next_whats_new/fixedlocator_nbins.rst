Better tick selection in ``FixedLocator`` with *nbins*
------------------------------------------------------

When `~.ticker.FixedLocator` subsamples its locations because of *nbins*, it
now makes full use of the documented limit of *nbins* + 1 ticks. Previously,
it returned at most *nbins* ticks and often fewer; e.g. 11 locations with
``nbins=5`` now result in 6 ticks ``[0, 2, 4, 6, 8, 10]`` instead of 4 ticks
``[0, 3, 6, 9]``.
