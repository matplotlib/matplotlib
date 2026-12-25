User-interface gallery thumbnails
=================================

These images show the output of examples in
galleries/examples/user_interfaces/. They are selected by each example's
sphinx_gallery_thumbnail_path comment; the examples still have _sgskip suffixes
and do not run during documentation builds.

Capture environment
-------------------

The initial images were captured from Matplotlib commit
20e873702be01a4e9f2a340aebe19209be824751 on Debian 13 (arm64), with Python 3.13.5,
NumPy 2.5.5, Pillow 11.1.0, GTK 3.24.49, GTK 4.18.6, and wxPython 4.2.3
(wxWidgets 3.2.7, GTK3). The Flask example used Flask 3.1.3. Native windows were
displayed on a 1600x1200 Xvfb screen using Openbox and the default GTK theme.
The filename suffix records the GTK, wxPython, or Flask version, respectively.

Capturing native windows
------------------------

Install Matplotlib and the relevant GUI dependencies, then run the example on
an X11 desktop. GTK also needs its SVG image loader (librsvg2-common on Debian)
to display the toolbar icons. For an isolated desktop, start Xvfb and Openbox:

    Xvfb :99 -screen 0 1600x1200x24 &
    export DISPLAY=:99
    export GSK_RENDERER=cairo
    openbox &

From the repository root, launch an example with a fixed random seed (used by
the spreadsheet examples):

    example=galleries/examples/user_interfaces/gtk3_spreadsheet_sgskip.py
    python -c 'import runpy, sys, numpy as np; np.random.seed(19680801); runpy.run_path(sys.argv[1], run_name="__main__")' "$example" &
    example_pid=$!

Wait for the window and plot to finish drawing. With xdotool and ImageMagick
installed, select its window, move the pointer away, and capture the window
including its decorations:

    window_id=$(xdotool search --onlyvisible --pid "$example_pid" | tail -n 1)
    xdotool windowmove "$window_id" 30 30
    xdotool windowactivate --sync "$window_id"
    xdotool mousemove 1500 1100
    magick import -window "$window_id" -frame screenshot.png

Use the initial application state. Resize these windows before capturing so
that the plots and controls are fully visible (names omit the _sgskip.py suffix):

    embedding_in_gtk3, embedding_in_gtk4, mpl_with_glade3   840x680
    embedding_in_wx2, embedding_in_wx4, wxcursor_demo      640x600
    embedding_in_wx3, embedding_in_wx5                    640x500
    fourier_demo_wx                                      760x680
    mathtext_wx                                          800x720

The other examples use their default window sizes. For example:

    xdotool windowsize "$window_id" 840 680

Wait for the resized window to redraw, then capture it. Close each application
before launching the next example. Do not crop out controls or toolbars.

Capturing the Flask output
--------------------------

The Flask example returns an HTML page containing only a PNG image. Obtain that
image from the application's response using Flask's test client:

    import base64
    from pathlib import Path
    import re
    import runpy

    app = runpy.run_path(
        'galleries/examples/user_interfaces/web_application_server_sgskip.py'
    )['app']
    response = app.test_client().get('/')
    assert response.status_code == 200
    data = re.search("data:image/png;base64,([^']+)",
                     response.get_data(as_text=True))[1]
    Path('screenshot.png').write_bytes(base64.b64decode(data))

Preparing thumbnails
---------------------

Fit the screenshot into 320x224 pixels without stretching it. Add transparent
padding to fill the remaining space. The initial images used Pillow:

    from PIL import Image, ImageOps

    image = Image.open('screenshot.png').convert('RGBA')
    thumbnail = ImageOps.pad(
        image, (320, 224), method=Image.Resampling.LANCZOS, color=(0, 0, 0, 0))
    thumbnail.save('thumbnail.png', optimize=True)

Apply lossless PNG optimization (the repository has an oxipng pre-commit hook),
then save the result here with the toolkit version in its filename. Update the
example's sphinx_gallery_thumbnail_path comment if the filename changes. Build
the gallery and inspect the resulting thumbnail before committing it.
