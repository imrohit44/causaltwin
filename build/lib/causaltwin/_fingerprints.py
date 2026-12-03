"""Shared deterministic fingerprints for registered telemetry."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd


def compute_dataset_fingerprint(data: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 content fingerprint for a DataFrame.

    Uses ``pd.util.hash_pandas_object``; distinct NaN payloads or signed zeroes
    may canonicalize, and object-dtype values rely on Python hash consistency.
    """
    hasher = hashlib.sha256()
    col_names = tuple(str(col) for col in data.columns)
    dtype_names = tuple(str(dtype) for dtype in data.dtypes)
    hasher.update(json.dumps(col_names).encode("utf-8"))
    hasher.update(json.dumps(dtype_names).encode("utf-8"))

    if len(data) > 0:
        index_hashes = pd.util.hash_pandas_object(
            pd.Series(data.index), index=False
        ).to_numpy(dtype=np.uint64)
        hasher.update(index_hashes.tobytes())

        row_hashes = pd.util.hash_pandas_object(data, index=False).to_numpy(
            dtype=np.uint64
        )
        hasher.update(row_hashes.tobytes())
    return hasher.hexdigest()
