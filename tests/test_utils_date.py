"""Unit tests for date-based season and week logic."""

from datetime import date

import pytest

import nflreadpy.utils_date as utils_date


def _pin_today(monkeypatch, today: date) -> None:
    class FixedDate(date):
        @classmethod
        def today(cls):
            return cls(today.year, today.month, today.day)

    monkeypatch.setattr(utils_date, "date", FixedDate)


@pytest.mark.parametrize(
    ("today", "season", "week"),
    [
        # 2026: Labor Day 09-07, season starts 09-09
        (date(2026, 9, 8), 2025, 22),
        (date(2026, 9, 9), 2026, 1),
        (date(2026, 9, 10), 2026, 1),
        (date(2026, 9, 15), 2026, 1),
        (date(2026, 9, 16), 2026, 2),
        # 2021: Sept 1 is a Wednesday, Labor Day 09-06, season starts 09-08
        (date(2021, 9, 7), 2020, 22),
        (date(2021, 9, 9), 2021, 1),
        (date(2021, 9, 15), 2021, 2),
        # 2022: Sept 1 is a Thursday, Labor Day 09-05, season starts 09-07
        (date(2022, 9, 8), 2022, 1),
        (date(2022, 9, 14), 2022, 2),
        # 2024: regular year, Labor Day 09-02, season starts 09-04
        (date(2024, 9, 3), 2023, 22),
        (date(2024, 9, 5), 2024, 1),
        (date(2024, 9, 11), 2024, 2),
    ],
)
def test_current_season_and_week_by_date(monkeypatch, today, season, week):
    _pin_today(monkeypatch, today)
    assert utils_date.get_current_season() == season
    assert utils_date.get_current_week(use_date=True) == week
