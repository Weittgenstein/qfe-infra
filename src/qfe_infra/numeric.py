"""Shared real-valued inputs. Domain restrictions belong to the calling model."""
from math import isfinite
from numbers import Real

import numpy as np


def finite_real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"Expected finite {name}")
    return float(value)


def finite_array(values, name):
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError(f"Expected finite real {name}")
    return raw.astype(float, copy=False)
