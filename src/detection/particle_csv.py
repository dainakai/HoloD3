"""Optional Polars serialization for already-computed particle measurements."""
from __future__ import annotations

import os
from typing import TextIO

import numpy as np
import pandas as pd
import polars as pl


def _column(column: pd.Series) -> pl.Series | None:
    """Keep pandas spelling for booleans, nulls, and floats near scientific notation."""
    name = column.name
    dtype = column.dtype
    if isinstance(dtype, pd.StringDtype) or dtype == np.dtype(object):
        items = column.to_numpy(dtype=object, na_value=None).tolist()
        if any(x is not None and (not isinstance(x, str) or "\r" in x) for x in items):
            return None
        # A blank field is unquoted in the original multi-column CSV.
        return pl.Series(name, [s or None for s in items], dtype=pl.String)
    if not isinstance(dtype, np.dtype) or not dtype.isnative:
        return None
    values = column.to_numpy(copy=False)
    if dtype.kind == "b":
        return pl.Series(name, ["True" if b else "False" for b in values], dtype=pl.String)
    if dtype.kind in "iu":
        return pl.Series(name, values)
    if dtype not in (np.dtype("float32"), np.dtype("float64")):
        return None
    magnitude = np.abs(values)
    if np.any(((magnitude != 0) & (magnitude <= 1e-4)) | (magnitude >= 1e6)):
        # NumPy's float32 exponent cutoff differs from both float64 and Polars.
        with np.errstate(invalid="ignore"):
            text = values.astype(str).astype(object)
        text[np.isnan(values)] = None
        return pl.Series(name, text.tolist(), dtype=pl.String)
    return pl.Series(name, values, nan_to_null=True)


def write_particle_csv(rows: pd.DataFrame, output: TextIO, *, header: bool) -> int:
    """Write at most 4096 records per buffer. Return the number handled by Polars."""
    columns = rows.columns
    if (
        rows.empty or len(columns) < 2 or not columns.is_unique
        or any(not isinstance(c, str) or not c or "\r" in c for c in columns)
    ):
        rows.to_csv(output, header=header, index=False)
        return 0

    written = 0
    for start in range(0, len(rows), 4096):
        chunk = rows.iloc[start : start + 4096]
        series = [_column(col) for _, col in chunk.items()]
        if any(col is None for col in series):
            chunk.to_csv(output, header=header, index=False)
        else:
            output.write(pl.DataFrame(series).write_csv(include_header=header, line_terminator=os.linesep))
            written += len(chunk)
        header = False
    return written
