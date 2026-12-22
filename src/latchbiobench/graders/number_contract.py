"""Finite number validation utilities.

Adapted from https://github.com/latchbio/latch-eval-tools (Apache-2.0 License).
"""

from __future__ import annotations

import math
from typing import TypeGuard


def is_finite_number(value: object) -> TypeGuard[int | float]:
    """Return whether ``value`` is a finite JSON number (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        parsed = float(value)
    except OverflowError:
        return False
    return math.isfinite(parsed)
