# python -m gpuqa ile calismayi saglar.
"""Entry point for python -m gpuqa."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
