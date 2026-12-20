"""CE7F. Compare realized excess-return moments at a common training normalization."""
import numpy as np
import pandas as pd

from .moments import linear_sdf
from .sample import _partition, _sample
from .two_pass import _mean_table


def compare_kernels(returns, factors, structural, *, train_end, holdout, lags=0, as_of=None):
    """Inputs are dated realizations, never signals. Normalize both kernels to training mean one."""
    r, f = _sample(returns, factors, as_of)
    split, held = _partition(r, f, train_end, holdout)
    if not isinstance(structural, pd.Series):
        raise ValueError("Expected one structural kernel")
    _, values = _sample(returns, structural.to_frame("kernel"), as_of)
    if (values.kernel <= 0).any() or len(r)-split <= max(1, lags):
        raise ValueError("Expected a positive kernel and enough test dates for HAC")
    model = linear_sdf(r.iloc[:split].drop(columns=list(held)), f.iloc[:split], lags=lags)
    scale = values.kernel.iloc[:split].mean()
    empirical = 1-(f-model.factor_means) @ model.fit.params
    kernels = pd.DataFrame(dict(structural=values.kernel/scale, empirical=empirical))
    kernels["training"] = np.arange(len(r)) < split
    products = dict(empirical=model.evaluate(r.iloc[split:], f.iloc[split:]),
                    structural=r.iloc[split:].mul(kernels.structural.iloc[split:], axis=0))
    errors, rms = {}, {}
    for key, frame in products.items():
        stats = _mean_table(frame, lags).rename(columns={"coefficient": "euler_error"})
        stats["held_out"] = stats.index.isin(held)
        errors[key] = stats
        rms[key] = np.sqrt(stats.loc[stats.held_out, "euler_error"].pow(2).mean())
    summary = dict(train_end=r.index[split-1].isoformat(), test_start=r.index[split].isoformat(),
                   test_end=r.index[-1].isoformat(), train=split, test=len(r)-split,
                   holdout=list(held), structural_scale=scale, factor_mean=model.factor_means.to_dict(),
                   slope=model.fit.params.to_dict(), gmm=model.fit.diagnostics, held_out_euler_rms=rms,
                   negative_empirical_fraction=(empirical.iloc[split:] < 0).mean())
    return summary, dict(kernels=kernels, products=pd.concat(products, names=["kernel", "date"]),
                         errors=pd.concat(errors, names=["kernel", "asset"]))
