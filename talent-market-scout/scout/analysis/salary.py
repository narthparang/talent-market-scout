"""Salary parsing and normalisation.

Real job feeds are messy: "$120,000 - $150,000 a year", "£45k", "₹12-18 LPA",
"$65/hr", "80000", "Competitive". The assignment asks for one currency and one
period, so every posting is normalised to an annual figure before any statistic
is computed, and the posting is marked as not disclosing pay when nothing usable
is there. Conversion to a single reporting currency happens later, in stats.py.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

Period = Literal["year", "month", "day", "hour", "unknown"]

# Longest symbols first so "A$" is not read as "$".
CURRENCY_SYMBOLS: list[tuple[str, str]] = [
    ("a$", "AUD"),
    ("c$", "CAD"),
    ("s$", "SGD"),
    ("hk$", "HKD"),
    ("nz$", "NZD"),
    ("r$", "BRL"),
    ("₹", "INR"),
    ("rs.", "INR"),
    ("inr", "INR"),
    ("$", "USD"),
    ("usd", "USD"),
    ("€", "EUR"),
    ("eur", "EUR"),
    ("£", "GBP"),
    ("gbp", "GBP"),
    ("¥", "JPY"),
    ("jpy", "JPY"),
]

CURRENCY_CODES = {
    "usd", "inr", "eur", "gbp", "aud", "cad", "sgd", "hkd", "nzd", "brl", "jpy",
    "aed", "chf", "sek", "nok", "dkk", "pln", "czk", "huf", "ron", "zar", "ngn",
    "kes", "egp", "ils", "try", "mxn", "cop", "ars", "clp", "pen", "php", "myr",
    "idr", "thb", "vnd", "pkr", "bdt", "lkr", "sar", "qar", "kwd", "cny", "krw",
    "twd", "uah",
}

PERIOD_MULTIPLIER = {"year": 1, "month": 12, "day": 260, "hour": 2080, "unknown": 1}

_HOUR = re.compile(r"\b(?:per\s*hour|hourly|/hr|/hour|an\s*hour|p\.?h\.?)\b|\bhr\b")
_DAY = re.compile(r"\b(?:per\s*day|daily|/day|a\s*day)\b")
_MONTH = re.compile(r"\b(?:per\s*month|monthly|/month|/mo|a\s*month|p\.?m\.?)\b")
_YEAR = re.compile(r"\b(?:per\s*year|per\s*annum|annually|annual|yearly|/year|/yr|a\s*year|p\.?a\.?|pa)\b")
_LPA = re.compile(r"\blpa\b|\blakhs?\b|\blacs?\b")

_NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([km]\b)?")


class SalaryParse(BaseModel):
    disclosed: bool = False
    low: float | None = None
    high: float | None = None
    annual_low: float | None = None
    annual_high: float | None = None
    currency: str | None = None
    period: Period = "unknown"
    implausible: bool = False
    note: str | None = None


def _detect_currency(text: str) -> str | None:
    for symbol, code in CURRENCY_SYMBOLS:
        if symbol in text:
            return code
    for token in re.split(r"[^a-z]+", text):
        if token in CURRENCY_CODES:
            return token.upper()
    return None


def _detect_period(text: str) -> Period:
    if _LPA.search(text):
        return "year"
    if _HOUR.search(text):
        return "hour"
    if _DAY.search(text):
        return "day"
    if _MONTH.search(text):
        return "month"
    if _YEAR.search(text):
        return "year"
    return "unknown"


def _numbers(text: str) -> list[float]:
    values: list[float] = []
    for raw, suffix in _NUMBER.findall(text):
        cleaned = raw.replace(",", "").rstrip(".")
        try:
            value = float(cleaned)
        except ValueError:
            continue
        suffix = (suffix or "").strip().lower()
        if suffix == "k":
            value *= 1_000
        elif suffix == "m":
            value *= 1_000_000
        values.append(value)
    return values


def parse_salary(raw: str | None, default_currency: str = "USD") -> SalaryParse:
    """Normalise one free-text salary string to an annual range.

    Never raises: an unparseable string is a posting that does not disclose pay,
    which the brief reports as a coverage number rather than a crash.
    """
    if not raw or not raw.strip():
        return SalaryParse()
    text = raw.strip().lower()
    if not re.search(r"\d", text):
        # "Competitive", "Negotiable", "DOE" ...
        return SalaryParse(note="no numeric pay in posting")

    values = _numbers(text)
    if not values:
        return SalaryParse(note="no numeric pay in posting")

    period = _detect_period(text)
    currency = _detect_currency(text) or default_currency
    lakh = bool(_LPA.search(text))
    if lakh:
        values = [v * 100_000 for v in values]

    low, high = min(values), max(values)
    if period == "unknown":
        # Infer the period from magnitude: nobody advertises a 65 annual salary,
        # and nobody advertises 120,000 per hour.
        if high < 250:
            period = "hour"
        elif high < 25_000:
            period = "month"
        else:
            period = "year"

    multiplier = PERIOD_MULTIPLIER[period]
    annual_low, annual_high = low * multiplier, high * multiplier

    implausible = annual_high < 3_000 or annual_high > 5_000_000
    note = "annualised from " + period if period != "year" else None
    if implausible:
        note = (note + "; " if note else "") + "outside plausible annual range"

    return SalaryParse(
        disclosed=not implausible,
        low=low,
        high=high,
        annual_low=annual_low,
        annual_high=annual_high,
        currency=currency,
        period=period,
        implausible=implausible,
        note=note,
    )


def midpoint(low: float | None, high: float | None) -> float | None:
    if low is None and high is None:
        return None
    if low is None:
        return high
    if high is None:
        return low
    return (low + high) / 2
