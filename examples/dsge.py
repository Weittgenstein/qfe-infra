"""Write CE4 shock paths and convergence checks as an offline report."""
import pandas as pd

from qfe_infra.reports import save_tables
from qfe_infra.economics.dsge import dsge_study


if __name__ == "__main__":
    summary, result = dsge_study()
    summary["steady"] = result["steady"]
    summary["iterations"] = {}
    tables = {}
    for path in result["paths"]:
        name = path["name"]
        key = f"{name}_{'linear' if path['linear'] else 'nonlinear'}_{path['scale']}"
        variables = (["capital", "output", "consumption", "gross_return"] if name == "rbc"
                     else ["output", "consumption", "inflation", "nominal_rate"])
        tables[key] = pd.DataFrame(path["rows"], columns=["quarter", "shock", *variables]).set_index("quarter")
        summary["iterations"][key] = path["iterations"]
    print(save_tables("outputs/dsge", summary, tables))
