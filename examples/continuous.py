"""Save stationary HJB/KFE solutions and time-dependent probability masses."""
import numpy as np
import pandas as pd

from qfe_infra.reports import save_tables
from qfe_infra.economics.continuous import continuous_study


if __name__ == "__main__":
    summary, result = continuous_study()
    tables = {}
    models = {m["name"]: m for m in summary["parameters"]["models"]}
    for row, stats in zip(result, summary["diagnostics"], strict=True):
        n = row["n"]
        key = f"{row['name']}_{n}"
        frame = pd.DataFrame(row["rows"], columns=["index", "state", "consumption", "value", "mass"])
        frame["assets"] = np.linspace(*models[row["name"]]["bounds"], n).repeat(2)
        tables[key] = frame.set_index(["index", "state"])
        stats.update(hjb_iterations=row["hjb_iterations"], bisections=row["bisections"])
        for path in row["paths"]:
            data = np.array(path["path"]).reshape(path["steps"], 2, n).transpose(0, 2, 1)
            tables[f"{key}_steps_{path['steps']}"] = pd.DataFrame(
                data.reshape(path["steps"], 2*n).T, index=tables[key].index,
                columns=range(1, path["steps"]+1))
    print(save_tables("outputs/continuous", summary, tables))
