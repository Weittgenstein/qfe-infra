"""Publish the discrete-household benchmark without requesting external data."""
import pandas as pd

from qfe_infra.reports import save_tables
from qfe_infra.economics.households import household_study


if __name__ == "__main__":
    report, results = household_study()
    tables = {}
    for result in results:
        key = result["grid"] + "_" + result["method"]
        tables[key] = pd.DataFrame(result.pop("rows"), columns=["node", "state", "saving", "value", "mass"])
    report["equilibria"] = results
    print(save_tables("outputs/households", report, tables))
