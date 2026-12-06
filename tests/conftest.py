from datetime import date
from decimal import Decimal

import pytest
from hypothesis import settings

from yubi_bonds.calendars import BDC
from yubi_bonds.day_count import DayCount
from yubi_bonds.schedule import TermSheet

settings.register_profile("ci", max_examples=60, deadline=None, derandomize=True)
settings.load_profile("ci")


def make(coupon="0.06", freq=2, dc=DayCount.THIRTY_360_US, issue=date(2020, 1, 15),
         maturity=date(2030, 1, 15), **kw):
    return TermSheet(isin="T", issue_date=issue, maturity_date=maturity,
                     coupon_rate=Decimal(coupon), frequency=freq, day_count=dc,
                     bdc=kw.pop("bdc", BDC.UNADJUSTED), **kw)


@pytest.fixture
def bond():
    return make
