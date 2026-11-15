"""Case, comorbidity and complication definitions (spec Section 5).

Each wraps the same :class:`~epiclaims.matcher.CodeMatcher` and adds a time
parameter whose *direction* is what distinguishes them:

* :class:`CaseDefinition` – ``reinfection_window_days`` after the anchor date
  during which further qualifying claims belong to the same case.
* :class:`ComorbidityDefinition` – ``lookback_days`` **before** the anchor
  date (a pre-existing condition).
* :class:`ComplicationDefinition` – ``followup_days`` **after** the anchor date
  (an outcome arising from the case).

Comorbidities and complications are deliberately separate types: they differ
in both time direction and meaning and must never be conflated.
"""

from __future__ import annotations

from dataclasses import dataclass

from .matcher import CodeMatcher

#: Default comorbidity lookback, matching the standard claims-based
#: comorbidity-measurement convention of one year before the index date.
DEFAULT_LOOKBACK_DAYS = 365


def _check_days(name: str, value: int, *, allow_zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int number of days, got {value!r}")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'>= 0' if allow_zero else '> 0'}, got {value}")


@dataclass(frozen=True)
class CaseDefinition:
    """Which claims qualify as evidence of a disease, and how they group into cases.

    Parameters
    ----------
    name
        Short identifier, e.g. ``"influenza"``.
    matcher
        The :class:`CodeMatcher` selecting qualifying claims.
    reinfection_window_days
        Days after the anchor date during which further qualifying claims are
        folded into the *same* case. A qualifying claim beyond the window opens
        a new, separate case. **Required, with no default**: the right value is
        an epidemiological judgment (for diseases with lasting immunity it
        approximates the non-reinfection period; for diseases without it, how
        long one treatment episode's claims trail the index encounter). See the
        CDC NNDSS / CSTE case definitions for each condition's new-case rule.
    source
        Citation for where the code set and window come from.
    description
        Free-text notes.
    needs_review
        If set, a parameter of this definition is an unverified placeholder;
        :func:`epiclaims.build_episodes` emits this text as a ``UserWarning``
        every time the definition is used.
    """

    name: str
    matcher: CodeMatcher
    reinfection_window_days: int
    source: str = ""
    description: str = ""
    needs_review: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.matcher, CodeMatcher):
            raise TypeError("matcher must be a CodeMatcher")
        _check_days("reinfection_window_days", self.reinfection_window_days)


@dataclass(frozen=True)
class ComorbidityDefinition:
    """A pre-existing condition: matching claim in the ``lookback_days``
    strictly **before** the case anchor date, i.e. in
    ``[anchor - lookback_days, anchor)``.

    The anchor date itself is excluded so that conditions coded at the index
    encounter (which may be manifestations of the case) are not counted as
    pre-existing.
    """

    name: str
    matcher: CodeMatcher
    lookback_days: int = DEFAULT_LOOKBACK_DAYS
    source: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.matcher, CodeMatcher):
            raise TypeError("matcher must be a CodeMatcher")
        _check_days("lookback_days", self.lookback_days)


@dataclass(frozen=True)
class ComplicationDefinition:
    """A code-based complication: matching claim in the ``followup_days``
    **after** the case anchor date, i.e. in ``(anchor, anchor + followup_days]``.

    The anchor date is excluded by default (a code on the index encounter
    describes the presentation, not something arising from the case); set
    ``include_anchor_date=True`` to count it.
    """

    name: str
    matcher: CodeMatcher
    followup_days: int
    include_anchor_date: bool = False
    source: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.matcher, CodeMatcher):
            raise TypeError("matcher must be a CodeMatcher")
        _check_days("followup_days", self.followup_days)
