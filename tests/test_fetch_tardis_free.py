import datetime as dt
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "fetch_tardis_free", Path(__file__).resolve().parents[1] / "scripts" / "fetch_tardis_free.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_quota_refusal_parsed():
    body = '{"code": 277, "message": "This account has reached its data transfer limit.", "retryAfterSeconds": 213666}'
    assert m.parse_quota_refusal(429, body) == 213666.0


def test_other_responses_are_not_quota_refusals():
    assert m.parse_quota_refusal(429, "Too Many Requests") is None
    assert m.parse_quota_refusal(429, '{"code": 1}') is None
    assert m.parse_quota_refusal(401, '{"code": 277}') is None


def test_months_inclusive_across_year_end():
    out = m.months("2024-11", "2025-02")
    assert out == [dt.date(2024, 11, 1), dt.date(2024, 12, 1), dt.date(2025, 1, 1), dt.date(2025, 2, 1)]
    assert all(m.data.is_free_date(d) for d in out)
