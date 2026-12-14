"""Adapters: translate source-specific formats into the canonical tables
(spec Section 8).

An adapter is any callable returning :class:`epiclaims.schema.CanonicalData`.
The core engine never imports from this package.
"""

from .base import Adapter, combine_claims
from .cms_rif import read_cms_rif
from .cms_synthetic import download_cms_synthetic_puf, read_cms_synthetic_puf

__all__ = [
    "Adapter",
    "combine_claims",
    "download_cms_synthetic_puf",
    "read_cms_rif",
    "read_cms_synthetic_puf",
]
