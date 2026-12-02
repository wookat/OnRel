"""Reproduce Table 3: Broad diagnostic evaluation across five EPF markets and three backbones."""

from __future__ import annotations

from onrel.cli import main

if __name__ == "__main__":
    import sys

    main(["epf-diagnostic", *sys.argv[1:]])
