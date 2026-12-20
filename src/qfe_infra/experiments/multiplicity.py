"""Two-sided simultaneous inference on a predeclared panel of daily statistics."""
import numpy as np
import pandas as pd


def block_tests(daily, *, block_size, draws=999, seed=42, alpha=.05, min_days=20):
    """Sign-randomize entire calendar blocks jointly across all hypotheses.

    Under the null the block vectors must be invariant to independent sign
    changes. Do not compress missing dates or preselect columns by performance.
    """
    if (not isinstance(daily, pd.DataFrame) or daily.empty or not daily.index.is_unique
            or not daily.index.is_monotonic_increasing or not daily.columns.is_unique):
        raise ValueError("Expected a chronological panel with unique dates and hypotheses")
    if (any(type(n) is not int or n < 1 for n in (block_size, draws, min_days))
            or type(seed) is not int or seed < 0 or not 0 < alpha < 1):
        raise ValueError("Invalid block test settings")
    values = daily.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Nonfinite test statistic")
    days = np.isfinite(values).sum(axis=0)
    starts = np.arange(0, len(values), block_size)
    totals = np.add.reduceat(np.nan_to_num(values), starts, axis=0)
    counts = np.add.reduceat(np.isfinite(values).astype(int), starts, axis=0)
    blocks = (counts > 0).sum(axis=0)
    scale = np.linalg.norm(totals, axis=0)
    usable = (days >= min_days) & (blocks >= 2) & (scale > 0)
    # The denominator is invariant to sign changes. Untestable columns remain
    # in the declared family with statistic zero and p-value one.
    normalized = np.divide(totals, scale, out=np.zeros_like(totals), where=usable)
    observed = np.abs(normalized.sum(axis=0))
    raw = np.zeros(len(observed), dtype=int)
    joint = np.zeros_like(raw)
    rng = np.random.default_rng(seed)
    for start in range(0, draws, 256):
        signs = rng.choice([-1., 1.], size=(min(draws - start, 256), len(starts)))
        simulated = np.abs(signs @ normalized)
        raw += (simulated >= observed - 1e-12).sum(axis=0)
        joint += (simulated.max(axis=1, keepdims=True) >= observed - 1e-12).sum(axis=0)
    p = (1 + raw) / (1 + draws)
    adjusted = (1 + joint) / (1 + draws)
    order = np.argsort(p, kind="stable")
    holm = np.empty_like(p)
    holm[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return pd.DataFrame(dict(days=days, blocks=blocks, testable=usable, statistic=observed,
                             p_value=p, p_holm=holm, p_max=adjusted, reject_max=adjusted <= alpha,
                             reject_holm=holm <= alpha), index=daily.columns).rename_axis("factor")


def noise_study(*, trials=100, candidates=12, blocks=20, block_size=5, draws=999,
                seed=42, alpha=.05):
    """Repeat the complete family under a known joint null with correlated signals."""
    if (any(type(n) is not int or n < 1 for n in (trials, candidates, blocks, block_size))
            or blocks < 2 or type(seed) is not int or seed < 0):
        raise ValueError("Invalid noise design")
    rng = np.random.default_rng(seed)
    rows = []
    for trial in range(trials):
        # Shared market and hypothesis shocks persist within a block.
        shock = rng.normal(size=(blocks, 1)) + rng.normal(size=(blocks, candidates))
        values = np.repeat(shock, block_size, axis=0)
        values += rng.normal(size=values.shape)
        result = block_tests(pd.DataFrame(values), block_size=block_size, draws=draws,
                             seed=int(rng.integers(2**32)), min_days=1, alpha=alpha)
        rows.append(dict(trial=trial, raw=int((result.p_value <= alpha).sum()),
                         holm=int(result.reject_holm.sum()), max_t=int(result.reject_max.sum())))
    return pd.DataFrame(rows).set_index("trial")
