"""Entry point for `python -m premixdb`."""

from __future__ import annotations

import sys

from premixdb.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
