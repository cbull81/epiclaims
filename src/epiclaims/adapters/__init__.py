"""Adapters: translate source-specific formats into the canonical tables
(spec Section 8).

An adapter is any callable returning :class:`epiclaims.schema.CanonicalData`.
The core engine never imports from this package.
"""

from .base import Adapter, combine_claims
from .cms_rif import read_cms_rif

__all__ = ["Adapter", "combine_claims", "read_cms_rif"]
