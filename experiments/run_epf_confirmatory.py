"""Reproduce Table 2(a): Confirmatory evaluation of OnRel on Electricity Price Forecasting."""

from __future__ import annotations

from onrel.cli import main

if __name__ == "__main__":
    import sys

    main(["epf-confirmatory", *sys.argv[1:]])
