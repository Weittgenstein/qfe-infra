"""Calibrate US household references and change one persistence assumption offline."""
import argparse
from pathlib import Path

import pandas as pd

from qfe_infra._reports import save_tables
from qfe_infra.economics.us_households import calibrate_us
from qfe_infra.economics.us_survey import scf_moments


def comparison(survey, *, comparison_rate=None, persistence=.85):
    moments = survey["moments"]
    reference = calibrate_us(moments, uncertainty=survey["uncertainty"],
                             comparison_rate=comparison_rate)
    project = calibrate_us(moments, persistence=persistence)
    rows = []
    for name, results in (("reference", reference), ("project", project)):
        rows.append(dict(scenario=name, persistence=results["aiyagari"]["parameters"]["annual_persistence"],
                         annual_beta=results["aiyagari"]["parameters"]["beta"],
                         quarterly_beta=results["hank"]["parameters"]["beta"],
                         mpc=results["hank"]["diagnostics"]["mpc"],
                         impact=results["hank"]["response"]["output_change"][0],
                         saving_at_64=results["lifecycle"]["profile"]["saving"][39]))
    return dict(survey=survey, reference=reference, project=project), dict(comparison=pd.DataFrame(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("market_data/expansion/survey"))
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--comparison-rate", type=float)
    parser.add_argument("--persistence", type=float, default=.85)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/us_households"))
    args = parser.parse_args()
    survey = scf_moments(args.root, as_of=args.as_of)
    result = comparison(survey, comparison_rate=args.comparison_rate, persistence=args.persistence)
    result[0]["as_of"] = args.as_of
    print(save_tables(args.output_dir, *result))
