from scout.analysis.salary import midpoint, parse_salary


def test_annual_range():
    parsed = parse_salary("$120,000 - $150,000 a year")
    assert parsed.disclosed and parsed.currency == "USD" and parsed.period == "year"
    assert (parsed.annual_low, parsed.annual_high) == (120_000, 150_000)


def test_short_suffix_and_symbol():
    parsed = parse_salary("£45k")
    assert parsed.currency == "GBP" and parsed.annual_high == 45_000


def test_indian_lakhs():
    parsed = parse_salary("₹12-18 LPA")
    assert parsed.currency == "INR" and parsed.annual_low == 1_200_000


def test_hourly_is_annualised():
    parsed = parse_salary("$65/hr")
    assert parsed.period == "hour"
    assert parsed.annual_high == 65 * 2080


def test_monthly_and_daily():
    assert parse_salary("$5,000 per month").annual_high == 60_000
    assert parse_salary("$300 a day").annual_high == 300 * 260


def test_period_inferred_from_magnitude():
    assert parse_salary("120000").period == "year"
    assert parse_salary("9500").period == "month"
    assert parse_salary("45").period == "hour"


def test_missing_pay_is_not_disclosed():
    for raw in ["", None, "Competitive", "DOE", "Negotiable"]:
        assert parse_salary(raw).disclosed is False


def test_implausible_is_rejected():
    parsed = parse_salary("$0")
    assert parsed.disclosed is False and parsed.implausible is True


def test_midpoint():
    assert midpoint(100, 200) == 150
    assert midpoint(None, 200) == 200
    assert midpoint(None, None) is None
