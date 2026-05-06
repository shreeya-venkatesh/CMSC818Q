"""Entry point — delegates entirely to pipeline.run."""

import sys

from pipeline.run import main

if __name__ == "__main__":
    main(sys.argv[1:])
