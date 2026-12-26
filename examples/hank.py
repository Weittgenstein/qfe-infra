"""Publish HANK levels, household scenarios and sequence-space response matrices."""
import pandas as pd

from qfe_infra.reports import save_tables
from qfe_infra.economics.hank import SCENARIOS, hank_study


if __name__ == "__main__":
    summary, result = hank_study()
    tables = {}
    T = summary["parameters"]["periods"]
    for row in result:
        prefix = f"assets_{row['assets']}_"
        for k, values in row["jacobian"].items():
            tables[prefix+"jacobian_"+k] = pd.DataFrame(
                values, index=pd.RangeIndex(1, T+1, name="period"), columns=range(1, T+1))
        for name, scenario in zip(SCENARIOS, row["paths"], strict=True):
            tables[prefix+name] = pd.DataFrame(scenario["path"], columns=[
                "period", "shock", "output", "log_inflation", "nominal_gross", "real_gross", "tax",
                "price", "consumption"]).set_index("period")
            tables[prefix+name+"_households"] = pd.DataFrame(scenario["agents"], columns=[
                "period", "type", "bonds", "shares", "young_consumption", "old_low_low", "old_low_high",
                "old_high_low", "old_high_high"]).set_index(["period", "type"])
    print(save_tables("outputs/hank", summary, tables))
