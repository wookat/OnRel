"""Reproduce Table 2(b): Confirmatory evaluation of OnRel on four USGS hydrology gauges."""

from __future__ import annotations

from onrel.cli import main

if __name__ == "__main__":
    import sys

    main(["hydrology-confirmatory", *sys.argv[1:]])
