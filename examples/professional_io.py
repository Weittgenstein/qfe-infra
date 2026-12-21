"""Estimate normal tastes, reprice entry equilibria and stress-test a separate finance grid."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from qfe_infra._reports import save_tables
from qfe_infra.economics import mixed_demand as demand
from qfe_infra.economics.finance_grid import financial_refinement
from qfe_infra.economics.product_market import bertrand
from qfe_infra.economics.production_pricing import production_pricing_study, replicate_claim


def product_study(with_pyblp):
    sample = demand.paired_markets()
    actual = sample.query("market_ids == 0")
    owners = actual.firm_ids.to_numpy()
    x, truth, costs = [a.to_numpy() for a in (actual.taste, actual.truth_quality, actual.truth_cost)]
    base = bertrand(truth, costs, owners, 1.25)
    limit = demand.mixed_bertrand(truth, x, costs, owners, sensitivity=1.25, dispersion=0.)
    check = max(np.max(abs(limit["prices"]-base["price"])), np.max(abs(limit["shares"]-base["share"])))
    if check > 1e-10:
        raise ArithmeticError("Failed homogeneous reduction")
    tables = dict(synthetic=sample)
    alpha, sigma, quality = 1.25, .65, truth
    fits = []
    if with_pyblp:
        instruments = ("cost_shift", "peer_shift", "other_shift")
        argument = "At each fixed cost vector the panel pairs opposite utility innovations."
        for nodes, start, count in ((15, .2, 3), (25, 1.1, 3), (25, .45, 2), (25, .2, 3)):
            report, fitted, substitution = demand.estimate_demand(
                sample.drop(columns=["truth_cost", "truth_quality"]), instruments=instruments[:count],
                exclusion=argument, nodes=nodes, start=start)
            alpha, sigma = report["sensitivity"], report["dispersion"]
            report.update(cost_error=float(max(abs(fitted.cost-sample.truth_cost))),
                          quality_error=float(max(abs(fitted.quality-sample.truth_quality))))
            if max(report["cost_error"], report["quality_error"], abs(alpha-1.25), abs(sigma-.65)) > 1e-5:
                raise ArithmeticError("Synthetic recovery failed")
            fits.append(report)
        tables.update(fitted=fitted, substitution=substitution)
        active = fitted.query("market_ids == 0")
        quality, costs = active.quality.to_numpy(), active.cost.to_numpy()
    params = dict(sensitivity=alpha, dispersion=sigma)
    same = demand.mixed_bertrand(quality, x, costs, owners, **params)
    merged = demand.mixed_bertrand(quality, x, costs, ["A", "A", "A", "C"], **params)
    tables["ownership"] = pd.DataFrame(dict(product=actual.product_ids, base=same["prices"],
                                             merged=merged["prices"], unit_cost=costs))
    games, equilibria = {}, {}
    for size in (7000, 10000, 16000):
        game = demand.participation(quality, x, costs, owners, market_size=size,
                                    fixed=dict(A=650, B=1200, C=650), entry=dict(A=500, B=300, C=350),
                                    incumbents=("A", "B"), **params)
        games[size] = game
        equilibria[str(size)] = game.loc[game.pure, "active"].drop_duplicates().to_list()
    tables["participation"] = pd.concat(games, names=["market_size", "row"])
    return dict(sample="synthetic", seed=2601, homogeneous_error=float(check), fits=fits,
                pure_equilibria=equilibria, max_price_residual=max(same["max_first_order_error"],
                                                                   merged["max_first_order_error"]),
                demand_sha256=sha256(Path(demand.__file__).read_bytes()).hexdigest()), tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-pyblp", action="store_true")
    parser.add_argument("--finance", action="store_true")
    parser.add_argument("--intervals", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/professional_io"))
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        meta, tables = product_study(args.with_pyblp)
    meta["versions"] = {p: version(p) for p in ("numpy", "pandas", "scipy")}
    if args.finance:
        report, grids = financial_refinement(intervals=args.intervals)
        meta["finance"] = report
        tables.update(grids)
        report, equilibria = production_pricing_study()
        tree = equilibria["equilibria"].loc["risky"]
        portfolio = replicate_claim(tree)
        bond = replicate_claim(tree, stock=False)
        if not portfolio["spanned"] or abs(portfolio["price"]-tree.claim[0]) > 1e-10 or bond["spanned"]:
            raise ArithmeticError("Failed market completeness check")
        meta["replication"] = dict(stock_and_bond=portfolio, bond_only=bond, production=report)
        tables.update(equilibria)
    print((save_tables(args.output_dir, meta, tables)/"summary.json").resolve())


if __name__ == "__main__":
    main()
