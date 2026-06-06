"""Convenience runner for local development without installing the package."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qrpie.logging_config import logger

logger.info("Generating market data")
logger.info("Running optimizer")
logger.info("Running backtest")
logger.info("Calculating risk metrics")

from qrpie.cli import main


if __name__ == "__main__":
    raise SystemExit(main())

