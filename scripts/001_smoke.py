from __future__ import annotations

import sys

from sec_risk_pricing.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["smoke", *sys.argv[1:]]))
