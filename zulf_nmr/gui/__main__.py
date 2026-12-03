"""Entry point: python -m zulf_nmr.gui"""

import sys

from zulf_nmr.gui.vtk_viewer import VIEWER_ARGUMENT

if len(sys.argv) > 2 and sys.argv[1] == VIEWER_ARGUMENT:
    from zulf_nmr.gui.vtk_viewer import run

    run(sys.argv[2:])
else:
    from zulf_nmr.gui.app import main

    main()
