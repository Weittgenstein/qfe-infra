"""CPU sequence forecasts and a separate positive stochastic discount factor."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from ..asset_pricing.kernels import compare_kernels
from ..asset_pricing.sample import _partition, _sample


def _optimize(parameters, loss, steps):
    optimizer = torch.optim.Adam(parameters, lr=.02)
    for _ in range(steps):
        optimizer.zero_grad()
        objective = loss()
        if not torch.isfinite(objective):
            raise FloatingPointError("Nonfinite neural objective")
        objective.backward()
        optimizer.step()


def gru_forecast(x, y, test, *, window, seed):
    """Independent chronological windows per symbol. Never carry hidden state across rows."""
    scaler = StandardScaler().fit(x)
    target = StandardScaler().fit(y.to_frame())

    def sequence(frame):
        a = scaler.transform(frame).reshape(len(frame), window, -1)
        return torch.tensor(a, dtype=torch.float64)

    train = sequence(x)
    labels = torch.tensor(target.transform(y.to_frame()), dtype=torch.float64)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        gru = nn.GRU(train.shape[-1], 8, batch_first=True, dtype=torch.float64)
        readout = nn.Linear(8, 1, dtype=torch.float64)

        def predict(batch):
            _, state = gru(batch)
            return readout(state[-1])

        _optimize([*gru.parameters(), *readout.parameters()], lambda: (predict(train)-labels).square().mean(), 24)
        with torch.no_grad():
            raw = predict(sequence(test)).numpy()
    return pd.Series(target.inverse_transform(raw).ravel(), index=test.index, name="prediction")


def pricing_sample():
    """Five states. A positive pricing kernel plus independent mean-zero payoff noise."""
    z = np.arange(-2., 3.)
    prob = np.array([.08, .22, .4, .22, .08])
    kernel = np.exp(-.30*z-.15*z*z)
    kernel /= prob @ kernel
    payoff = 1+.03*np.column_stack([z, z**2, z+z**2, np.maximum(z, 0), (z < 0).astype(float)])
    excess = payoff/((prob*kernel) @ payoff)-1
    if np.max(np.abs((prob*kernel) @ excess)) > 1e-12:
        raise ArithmeticError("Population Euler moments failed")
    rng = np.random.default_rng(2104)
    state = rng.choice(len(prob), size=720, p=prob)
    dates = pd.bdate_range("2016-01-04", periods=len(state), name="date", tz="UTC")
    r = pd.DataFrame(excess[state]+rng.uniform(-.01, .01, (len(state), 5)), index=dates,
                     columns=["linear", "convex", "mixed", "call", "digital"])
    return r, pd.DataFrame({"state": z[state]}, index=dates), dict(train_end=dates[479], holdout=["call", "digital"])


def price_kernel(returns, factors, *, train_end, holdout, as_of=None):
    """Fit unconditional training moments. Realized factors enter pricing, never trading."""
    r, f = _sample(returns, factors, as_of)
    split, held = _partition(r, f, train_end, holdout)
    scaler = StandardScaler().fit(f.iloc[:split])
    inputs = torch.tensor(scaler.transform(f.iloc[:split]), dtype=torch.float64)
    claims = torch.tensor(r.iloc[:split].drop(columns=list(held)).to_numpy(), dtype=torch.float64)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2105)
        net = nn.Sequential(nn.Linear(inputs.shape[1], 8, dtype=torch.float64), nn.Tanh(),
                            nn.Linear(8, 1, dtype=torch.float64), nn.Softplus())

        def objective():
            m = net(inputs)
            m = m / m.mean()
            errors = (m*claims).mean(dim=0)
            return errors.square().mean() + 1e-6*(m-1).square().mean()

        _optimize(net.parameters(), objective, 200)
        with torch.no_grad():
            values = net(torch.tensor(scaler.transform(f), dtype=torch.float64)).flatten().numpy()
            loss = float(objective())

    # Reuse CE7F's common training normalization, frozen GMM benchmark and HAC inference.
    report, tables = compare_kernels(r, f, pd.Series(values, index=r.index),
                                     train_end=train_end, holdout=held, lags=3)
    names = {"structural": "neural", "empirical": "linear_gmm"}
    report["neural_scale"] = report.pop("structural_scale")
    report["held_out_euler_rms"] = {names[k]: v for k, v in report["held_out_euler_rms"].items()}
    report.update(training_loss=loss, seed=2105, steps=200, lags=3, training_assets=list(r.drop(columns=list(held))))
    tables["kernels"] = tables["kernels"].rename(columns=names)
    for name in ("products", "errors"):
        tables[name] = tables[name].rename(index=names, level="kernel")
    return report, dict(sample=r.join(f), **tables)
