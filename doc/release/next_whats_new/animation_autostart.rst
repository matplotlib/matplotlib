Control animation startup
-------------------------

Animations now accept an ``autostart`` parameter. Set it to ``False`` to draw
the initial animation state without starting playback, then call
:meth:`~matplotlib.animation.Animation.resume` to start playback. Pausing one
animation no longer pauses other animations that share its timer.
