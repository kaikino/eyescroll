"""Entry point of Eyescroll.app. The same executable is started again with
--tracker to run as the camera worker (see eyescroll.source.worker_command)."""

import sys

from eyescroll import main

sys.exit(main())
