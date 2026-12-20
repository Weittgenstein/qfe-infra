"""Compatibility entry point for python -m quant_engine."""
from qfe_infra.__main__ import backtest as main


if __name__ == "__main__":
    raise SystemExit(main())
