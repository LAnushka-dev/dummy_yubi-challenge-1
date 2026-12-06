"""Decimal context used by the reference engine."""
from __future__ import annotations

import functools
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Context, Decimal, localcontext

CTX = Context(prec=50, rounding=ROUND_HALF_EVEN)


def high_precision(fn):
    """Run ``fn`` under the 50-digit context regardless of thread / caller state."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        with localcontext(CTX):
            return fn(*a, **kw)
    return wrapper


def round_price(x: Decimal, places: int = 6) -> Decimal:
    """Market-style rounding (half-up) applied only at the reporting boundary."""
    return x.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
