"""CE10 identification checks for balanced synthetic single-fund panels."""
import numpy as np

from .structural import require


def _within(v):
    return (v - v.groupby(level="period").transform("mean")
            - v.groupby(level="asset").transform("mean") + v.mean()).to_numpy()


def _variance(score, periods, assets):
    """Two-way CR1 slope variance. The intersection is one observation."""
    n = len(score)

    def adjusted(v):
        return (v @ v)*len(v)/(len(v)-1)

    scores = score.reshape(periods, assets)
    return ((n-1)/(n-periods-assets) *
            (adjusted(scores.sum(axis=0))+adjusted(scores.sum(axis=1))-adjusted(score)))


def anderson_rubin(y, x, z, df, *, level=.95):
    """Invert the exact excluded-shifter F test of y+eta*x under Gaussian iid tastes.

    In the residualized regression the acceptance region is a quadratic
    inequality in eta. Do not truncate an unbounded set to the plotting grid.
    """
    from scipy.stats import f

    require(type(df) is int and df > 0 and 0 < level < 1 and y.shape == x.shape == z.shape
            and z.ndim == 1 and np.isfinite([y, x, z]).all() and z @ z > 0, "Invalid AR design")
    critical = float(f.ppf(level, 1, df))
    scale = critical*(z @ z)/(df+critical)
    zx, zy = z @ x, z @ y
    a, b, c = zx*zx-scale*(x @ x), zx*zy-scale*(x @ y), zy*zy-scale*(y @ y)
    # Equality and indeterminate cases cannot certify a bounded parameter.
    if a > 0 and b*b >= a*c:
        gap = np.sqrt(b*b-a*c)
        region, bounds = "bounded", [float((-b-gap)/a), float((-b+gap)/a)]
    elif a < 0 and b*b > a*c:
        gap = np.sqrt(b*b-a*c)
        region, bounds = "two_rays", [float((-b+gap)/a), float((-b-gap)/a)]
    elif a < 0 or (a == b == 0 and c <= 0):
        region, bounds = "all_real", []
    elif a == 0 and b != 0:
        region, bounds = ("upper_bound" if b > 0 else "lower_bound"), [float(-c/(2*b))]
    else:
        region, bounds = "empty", []
    return dict(region=region, bounds=bounds, confidence=level, residual_df=df,
                critical=critical, quadratic=[float(a), float(2*b), float(c)])


def identify(rows, *, as_of, identification, exclusion_valid, min_partial=.05):
    """Estimate one investor. Exclusion is a DGP assumption, not a regression test."""
    from .demand import estimate_demand

    require(type(exclusion_valid) is bool and 0 < min_partial < 1, "Invalid identifying assumptions")
    result = estimate_demand(rows, as_of=as_of, identification=identification)
    sample = result.sample
    counts = sample.index.to_frame(index=False).nunique()
    periods, assets = int(counts.period), int(counts.asset)
    require(counts.investor == 1 and len(sample) == periods*assets, "Expected a balanced single-fund panel")
    y, x, z = _within(np.log(sample.quantity)), _within(np.log(sample.price)), _within(sample.supply_shift)
    zx = z @ x
    require(abs(zx) > 1e-12*np.linalg.norm(x)*np.linalg.norm(z), "Unidentified slope")
    eta = -(z @ y)/zx
    first = result.iv.first_stage.loc["log_price"]
    variance = _variance(z*(y+eta*x)/zx, periods, assets)
    partial = zx**2/((x @ x)*(z @ z))
    slope = zx/(z @ z)
    first_variance = _variance(z*(x-slope*z)/(z @ z), periods, assets)
    require(first_variance > 0 and np.isfinite(first.statistic), "Invalid first-stage covariance")
    errors = dict(elasticity=abs(eta+result.iv.regression.params.log_price),
                  variance=abs(variance-result.iv.regression.covariance.at["log_price", "log_price"]),
                  ols=abs((x @ y)/(x @ x)-result.descriptive.params.log_price),
                  wald=abs(slope**2/first_variance-first.statistic),
                  partial=abs(partial-first.partial_r_squared))
    require(max(errors.values()) < 1e-8, "Independent IV or covariance check failed")
    ar = anderson_rubin(y, x, z, len(y)-periods-assets)
    if not exclusion_valid:
        decision = "invalid_exclusion"
    elif partial < min_partial or slope >= 0 or ar["region"] != "bounded":
        decision = "weak_or_wrong_sign"
    elif ar["bounds"][0] <= 1:
        decision = "outside_substitute_domain"
    else:
        decision = "admitted"
    return dict(investor=str(sample.index[0][2]), observations=len(sample), periods=periods, assets=assets,
                identification=identification, exclusion_valid=exclusion_valid, decision=decision,
                first_stage_slope=float(slope), partial_r_squared=float(partial),
                wald=float(first.statistic), reference=str(first.distribution),
                ols_slope=float(result.descriptive.params.log_price), iv_slope=float(-eta),
                elasticity=float(eta) if decision == "admitted" else None,
                diagnostic_variance=float(variance), ar=ar, errors=errors), sample
