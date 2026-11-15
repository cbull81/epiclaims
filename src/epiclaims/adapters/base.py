"""Adapter contract (spec Section 8.1)."""

from __future__ import annotations

from typing import Protocol, Sequence

import pandas as pd

from ..schema import CLAIMS_COLUMNS, CanonicalData, SchemaError, validate_claims


class Adapter(Protocol):
    """Anything that reads a source format and returns the canonical tables.

    ``chronic_conditions`` and ``outcomes`` may be ``None`` when the source
    does not supply them; the core engine degrades gracefully.
    """

    def __call__(self, *args, **kwargs) -> CanonicalData: ...


def combine_claims(*claim_tables: pd.DataFrame, sources: Sequence[str] | None = None) -> pd.DataFrame:
    """Stack canonical claims tables from several source files into one.

    Episode construction must see all of a beneficiary's claims across source
    files (e.g. inpatient stays *and* physician line-items for one infection),
    so adapters combine their per-file outputs with this before returning.
    ``claim_id`` must be unique across the combined table; pass ``sources`` to
    record each row's origin in a ``source_file`` column.
    """
    if not claim_tables:
        raise ValueError("pass at least one claims table")
    if sources is not None and len(sources) != len(claim_tables):
        raise ValueError("sources must match the number of claim tables")
    parts = []
    for i, t in enumerate(claim_tables):
        part = t.copy()
        if sources is not None:
            part["source_file"] = sources[i]
        parts.append(part)
    combined = pd.concat(parts, ignore_index=True)
    if combined["claim_id"].duplicated().any():
        raise SchemaError(
            "claim_id collides across source tables; prefix IDs per source before combining"
        )
    return validate_claims(combined)[list(CLAIMS_COLUMNS) + [c for c in combined.columns if c not in CLAIMS_COLUMNS]]


__all__ = ["Adapter", "CanonicalData", "combine_claims"]
