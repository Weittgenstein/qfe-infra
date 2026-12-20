"""Read a local French Data Library cut and independently check published returns."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd


ARCHIVES = {
    "official": "F-F_Research_Data_Factors_CSV.zip",
    "legs": "6_Portfolios_2x3_CSV.zip",
    "training": "25_Portfolios_5x5_CSV.zip",
    "test": "49_Industry_Portfolios_CSV.zip",
    "daily": "6_Portfolios_2x3_daily_CSV.zip",
}
LEGS = ("SMALL LoBM", "ME1 BM2", "SMALL HiBM", "BIG LoBM", "ME2 BM2", "BIG HiBM")
FACTORS = ("Mkt-RF", "SMB", "HML", "RF")
MONTHLY = "Average Value Weighted Returns -- Monthly"
ANNUAL = "Average Value Weighted Returns -- Annual"
DAILY = "Average Value Weighted Returns -- Daily"


@dataclass(frozen=True)
class MonthlySample:
    """Decimal total returns for portfolios, published factor spreads and one-month RF."""
    training: pd.DataFrame
    test: pd.DataFrame
    legs: pd.DataFrame
    official: pd.DataFrame
    annual_training: pd.DataFrame
    source: dict
    daily_legs: pd.DataFrame | None = None


def _archive(path):
    raw = path.read_bytes()
    with ZipFile(BytesIO(raw)) as archive:
        entries = archive.infolist()
        expected = path.name.removesuffix("_CSV.zip")+".csv"
        if (len(entries) != 1 or entries[0].filename.casefold() != expected.casefold()
                or entries[0].file_size > 64_000_000):
            raise ValueError(f"Unexpected CSV archive layout for {path.name}")
        lines = archive.read(entries[0]).decode("latin-1").splitlines()
    stamp = re.search(r"using the (\d{6}) CRSP database", lines[0] if lines else "")
    if not stamp:
        raise ValueError("Expected a dated CRSP archive")
    return lines, dict(name=path.name, bytes=len(raw), sha256=sha256(raw).hexdigest(),
                       vintage=stamp.group(1))


def _table(lines, title, width, first, last):
    # Only the first block of the requested frequency. Equal-weight tables follow it.
    header = next((i for i, line in enumerate(lines) if line.startswith(",")), None)
    if title:
        hits = [i for i, line in enumerate(lines) if line.strip() == title]
        if len(hits) != 1:
            raise ValueError(f"Expected one {title} block")
        header = hits[0]+1
    if header is None or header >= len(lines) or not lines[header].startswith(","):
        raise ValueError("Missing French table header")
    names = [s.strip() for s in lines[header].split(",")[1:]]
    if not all(names) or len(names) != len(set(names)):
        raise ValueError("Expected distinct portfolio labels")
    data = []
    for line in lines[header+1:]:
        if not line.strip():
            break
        key = line.partition(",")[0].strip()
        if not key.isdecimal() or len(key) != width:
            raise ValueError("Wrong return frequency")
        if first <= key <= last:
            if line.count(",") != len(names):
                raise ValueError("Malformed portfolio row")
            data.append(line.strip())
    if not data:
        raise ValueError("Empty return table in requested window")
    table = pd.read_csv(StringIO("\n".join(data)), index_col=0, header=None,
                        dtype=float, keep_default_na=False)
    table.columns = names
    table = table.replace([-99.99, -999.], np.nan)/100
    if np.isinf(table.to_numpy()).any() or (table < -1).any().any():
        raise ValueError("Invalid return")
    keys = table.index.astype(int).astype(str)
    stamps = pd.to_datetime(keys, format={4: "%Y", 6: "%Y%m", 8: "%Y%m%d"}[width], utc=True)
    if width == 4:
        stamps += pd.offsets.YearEnd()
    elif width == 6:
        stamps += pd.offsets.MonthEnd()
    if not stamps.is_unique or not stamps.is_monotonic_increasing:
        raise ValueError("Expected unique and increasing dates")
    table.index = stamps.rename("datetime")
    return table


def read_french(root, *, start="1963-07", end="2024-12", daily=False) -> MonthlySample:
    """Load the same CRSP vintage for all inputs. YYYY-MM bounds are inclusive."""
    for bound in (start, end):
        if not isinstance(bound, str) or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", bound):
            raise ValueError("Expected YYYY-MM boundaries")
    months = pd.period_range(start, end, freq="M")
    if months.empty or type(daily) is not bool:
        raise ValueError("Invalid study window or daily flag")
    sessions = months.to_timestamp("M").tz_localize("UTC")
    full_years = [y for y in sessions.year.unique() if (sessions.year == y).sum() == 12]
    if not full_years:
        raise ValueError("Reference requires a complete calendar year")
    tables, sources = {}, {}
    for key, name in ARCHIVES.items():
        if key == "daily" and not daily:
            continue
        lines, sources[key] = _archive(Path(root)/name)
        if key == "daily":
            from ..datasets.calendar import expected_sessions
            begin, finish = months[0].start_time.date(), sessions[-1].date()
            days = sorted(expected_sessions("XNYS", begin, finish))
            tables[key] = _table(lines, DAILY, 8, begin.strftime("%Y%m%d"), finish.strftime("%Y%m%d"))
            if list(tables[key].index.date) != days:
                raise ValueError("Daily file does not cover the expected trading calendar")
            continue
        table = _table(lines, None if key == "official" else MONTHLY,
                       6, start.replace("-", ""), end.replace("-", ""))
        if not table.index.equals(sessions):
            raise ValueError(f"Incomplete monthly calendar for {key}")
        tables[key] = table
        if key == "training":
            annual = _table(lines, ANNUAL, 4, str(full_years[0]), str(full_years[-1]))
            if annual.index.year.tolist() != full_years or not annual.columns.equals(table.columns):
                raise ValueError("Annual reference axes do not match monthly portfolios")
    if len({s["vintage"] for s in sources.values()}) != 1:
        raise ValueError("Mixed CRSP vintages")
    if (tuple(tables["official"]) != FACTORS or tuple(tables["legs"]) != LEGS
            or len(tables["training"].columns) != 25 or len(tables["test"].columns) != 49
            or daily and tuple(tables["daily"]) != LEGS):
        raise ValueError("Unexpected French portfolios or factors")
    source = dict(kind="French Data Library", vintage=sources["test"]["vintage"], archives=sources)
    return MonthlySample(tables["training"], tables["test"], tables["legs"], tables["official"],
                         annual, source, tables.get("daily"))


def reconstruct(legs: pd.DataFrame) -> pd.DataFrame:
    """SMB and HML from six total returns, with unit long and short exposures."""
    if not legs.columns.is_unique or set(legs) != set(LEGS):
        raise ValueError("Expected the six size and book-to-market portfolios")
    weights = np.array([[1, 1, 1, -1, -1, -1], [-1, 0, 1, -1, 0, 1]]) / np.array([[3], [2]])
    matrix = pd.DataFrame(weights.T, index=LEGS, columns=["SMB", "HML"])
    return legs @ matrix


def _compound(rows, published, *, interval, rounding, target_rounding):
    """Bound the effect of independent half-unit rounding on each gross return."""
    dates = rows.index + interval
    gross = rows+1
    if (not rows.columns.equals(published.columns) or not dates.unique().equals(published.index)
            or not np.isfinite(rows.to_numpy()).all() or not np.isfinite(published.to_numpy()).all()
            or (gross < 0).any().any()):
        raise ValueError("Incomplete or inconsistent reference inputs")

    def compound(x):
        return x.groupby(dates).prod()-1

    approx = compound(gross)
    lower = compound((gross-rounding).clip(lower=0))-target_rounding
    upper = compound(gross+rounding)+target_rounding
    miss = (published < lower-1e-13) | (published > upper+1e-13)
    error = (approx-published).abs()
    return approx, dict(rows=len(rows), periods=len(published), legs=len(published.columns),
                        max_abs_error=float(error.max().max()), outside_rounding=int(miss.sum().sum()))


def replication(sample: MonthlySample) -> tuple[dict, dict]:
    """Require agreement on official monthly factors and full-year buy-and-hold legs."""
    monthly = sample.training
    annual = sample.annual_training
    counts = monthly.groupby(monthly.index.year).size()
    years = counts[counts == 12].index
    if not len(years) or not years.equals(annual.index.year):
        raise ValueError("Missing calendar year in annual reference")
    selected = monthly.loc[monthly.index.year.isin(years)]
    built, ref = _compound(selected, annual, interval=pd.offsets.YearEnd(0),
                           rounding=5e-7, target_rounding=5e-7)
    if ref["outside_rounding"]:
        raise ValueError("Annual portfolio legs outside rounding bounds")
    portfolio = pd.DataFrame({"compounded": built.mean(axis=1), "published_legs": annual.mean(axis=1)})
    portfolio["difference"] = portfolio.compounded-portfolio.published_legs
    ref["equal_weight_max_abs_error"] = float(portfolio.difference.abs().max())

    estimates = reconstruct(sample.legs)
    official = sample.official[["SMB", "HML"]]
    if not estimates.index.equals(official.index):
        raise ValueError("Mismatched factor dates")
    delta = estimates-official
    if not np.isfinite(delta.to_numpy()).all() or (delta.abs() > 5.1e-5+1e-13).any().any():
        raise ValueError("Monthly factor replication outside rounding bounds")
    audit = dict(annual=ref, factor_max_abs_error=delta.abs().max().to_dict(),
                 factor_mean_abs_error=delta.abs().mean().to_dict(), months=len(delta))
    tables = dict(reference=portfolio, reference_legs=built-annual, replicated=estimates,
                  factor_differences=delta)
    if sample.daily_legs is not None:
        # Separate diagnostic. Daily-file compounding is not assumed to reproduce monthly data.
        by_day, diagnostic = _compound(sample.daily_legs, sample.legs, interval=pd.offsets.MonthEnd(0),
                                      rounding=5e-5, target_rounding=5e-7)
        audit["daily_diagnostic"] = diagnostic
        tables["daily_differences"] = by_day-sample.legs
    return audit, tables
