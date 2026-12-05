"""Offline unit tests for Batch A Optimization 3 (date_window, page offsets, tools)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import pytest

import agents.tools as tools_mod
import config.settings as cfg
from core.evidence_pages import (
    InvalidPageOffsetError,
    read_email_page,
    read_thread_evidence,
)
from core.filters import FilterSpec, InvalidDateHintError, date_window


TZ8 = timezone(timedelta(hours=8))
NOW = datetime(2026, 4, 29, 12, 0, 0, tzinfo=TZ8)  # Wednesday


def test_exception_classes_subclass_value_error():
    assert issubclass(InvalidDateHintError, ValueError)
    assert issubclass(InvalidPageOffsetError, ValueError)


@pytest.mark.parametrize(
    "hint,expected_start,expected_end",
    [
        ("今天", datetime(2026, 4, 29, 0, 0, tzinfo=TZ8), datetime(2026, 4, 30, 0, 0, tzinfo=TZ8)),
        ("today", datetime(2026, 4, 29, 0, 0, tzinfo=TZ8), datetime(2026, 4, 30, 0, 0, tzinfo=TZ8)),
        ("昨天", datetime(2026, 4, 28, 0, 0, tzinfo=TZ8), datetime(2026, 4, 29, 0, 0, tzinfo=TZ8)),
        ("yesterday", datetime(2026, 4, 28, 0, 0, tzinfo=TZ8), datetime(2026, 4, 29, 0, 0, tzinfo=TZ8)),
        ("前天", datetime(2026, 4, 27, 0, 0, tzinfo=TZ8), datetime(2026, 4, 28, 0, 0, tzinfo=TZ8)),
        ("Day Before Yesterday", datetime(2026, 4, 27, 0, 0, tzinfo=TZ8), datetime(2026, 4, 28, 0, 0, tzinfo=TZ8)),
        ("本周", datetime(2026, 4, 27, 0, 0, tzinfo=TZ8), datetime(2026, 5, 4, 0, 0, tzinfo=TZ8)),
        ("这周", datetime(2026, 4, 27, 0, 0, tzinfo=TZ8), datetime(2026, 5, 4, 0, 0, tzinfo=TZ8)),
        ("this week", datetime(2026, 4, 27, 0, 0, tzinfo=TZ8), datetime(2026, 5, 4, 0, 0, tzinfo=TZ8)),
        ("上周", datetime(2026, 4, 20, 0, 0, tzinfo=TZ8), datetime(2026, 4, 27, 0, 0, tzinfo=TZ8)),
        ("last week", datetime(2026, 4, 20, 0, 0, tzinfo=TZ8), datetime(2026, 4, 27, 0, 0, tzinfo=TZ8)),
        ("本月", datetime(2026, 4, 1, 0, 0, tzinfo=TZ8), datetime(2026, 5, 1, 0, 0, tzinfo=TZ8)),
        ("这个月", datetime(2026, 4, 1, 0, 0, tzinfo=TZ8), datetime(2026, 5, 1, 0, 0, tzinfo=TZ8)),
        ("this month", datetime(2026, 4, 1, 0, 0, tzinfo=TZ8), datetime(2026, 5, 1, 0, 0, tzinfo=TZ8)),
        ("上月", datetime(2026, 3, 1, 0, 0, tzinfo=TZ8), datetime(2026, 4, 1, 0, 0, tzinfo=TZ8)),
        ("上个月", datetime(2026, 3, 1, 0, 0, tzinfo=TZ8), datetime(2026, 4, 1, 0, 0, tzinfo=TZ8)),
        ("last month", datetime(2026, 3, 1, 0, 0, tzinfo=TZ8), datetime(2026, 4, 1, 0, 0, tzinfo=TZ8)),
        ("今年", datetime(2026, 1, 1, 0, 0, tzinfo=TZ8), datetime(2027, 1, 1, 0, 0, tzinfo=TZ8)),
        ("本年", datetime(2026, 1, 1, 0, 0, tzinfo=TZ8), datetime(2027, 1, 1, 0, 0, tzinfo=TZ8)),
        ("this year", datetime(2026, 1, 1, 0, 0, tzinfo=TZ8), datetime(2027, 1, 1, 0, 0, tzinfo=TZ8)),
        ("去年", datetime(2025, 1, 1, 0, 0, tzinfo=TZ8), datetime(2026, 1, 1, 0, 0, tzinfo=TZ8)),
        ("last year", datetime(2025, 1, 1, 0, 0, tzinfo=TZ8), datetime(2026, 1, 1, 0, 0, tzinfo=TZ8)),
        ("最近", NOW - timedelta(days=14), NOW),
        ("recent", NOW - timedelta(days=14), NOW),
        ("recently", NOW - timedelta(days=14), NOW),
    ],
)
def test_date_window_calendar_and_existing_aliases(hint, expected_start, expected_end):
    start, end = date_window(hint, NOW)
    assert (start, end) == (expected_start, expected_end)
    assert start.tzinfo == TZ8 and end.tzinfo == TZ8


@pytest.mark.parametrize(
    "hint,days",
    [
        ("最近1天", 1),
        ("近7天", 7),
        ("过去30天", 30),
        ("最近 14 天", 14),
        ("最近365天", 365),
        ("last 1 day", 1),
        ("past 1 day", 1),
        ("last_1_day", 1),
        ("past_1_day", 1),
        ("last 7 days", 7),
        ("past 30 days", 30),
        ("LAST_7_DAYS", 7),
        ("past_365_days", 365),
        ("1d", 1),
        ("7d", 7),
        ("30D", 30),
        ("365d", 365),
    ],
)
def test_date_window_relative_days(hint, days):
    start, end = date_window(hint, NOW)
    assert start == NOW - timedelta(days=days)
    assert end == NOW
    assert start.tzinfo == TZ8 and end.tzinfo == TZ8


@pytest.mark.parametrize(
    "hint,days",
    [
        ("最近一周", 7),
        ("近一周", 7),
        ("过去一周", 7),
        ("past week", 7),
        ("最近1周", 7),
        ("近2周", 14),
        ("过去4周", 28),
        ("last 1 week", 7),
        ("past 1 week", 7),
        ("last_1_week", 7),
        ("past_1_week", 7),
        ("last 3 weeks", 21),
        ("past 52 weeks", 364),
        ("last_2_weeks", 14),
        ("past_52_weeks", 364),
        ("最近一个月", 30),
        ("近一个月", 30),
        ("过去一个月", 30),
        ("past month", 30),
    ],
)
def test_date_window_relative_weeks_and_past_month(hint, days):
    start, end = date_window(hint, NOW)
    assert start == NOW - timedelta(days=days)
    assert end == NOW
    assert start.tzinfo == TZ8 and end.tzinfo == TZ8


def test_past_week_does_not_alter_calendar_last_week():
    cal_start, cal_end = date_window("last week", NOW)
    roll_start, roll_end = date_window("past week", NOW)
    assert (cal_start, cal_end) == (
        datetime(2026, 4, 20, 0, 0, tzinfo=TZ8),
        datetime(2026, 4, 27, 0, 0, tzinfo=TZ8),
    )
    assert (roll_start, roll_end) == (NOW - timedelta(days=7), NOW)
    assert (cal_start, cal_end) != (roll_start, roll_end)


@pytest.mark.parametrize(
    "now_dt,this_q,last_q",
    [
        (
            datetime(2026, 1, 31, 9, 0, tzinfo=TZ8),
            (datetime(2026, 1, 1, tzinfo=TZ8), datetime(2026, 4, 1, tzinfo=TZ8)),
            (datetime(2025, 10, 1, tzinfo=TZ8), datetime(2026, 1, 1, tzinfo=TZ8)),
        ),
        (
            datetime(2026, 4, 29, 12, 0, tzinfo=TZ8),
            (datetime(2026, 4, 1, tzinfo=TZ8), datetime(2026, 7, 1, tzinfo=TZ8)),
            (datetime(2026, 1, 1, tzinfo=TZ8), datetime(2026, 4, 1, tzinfo=TZ8)),
        ),
        (
            datetime(2024, 2, 29, 18, 0, tzinfo=TZ8),
            (datetime(2024, 1, 1, tzinfo=TZ8), datetime(2024, 4, 1, tzinfo=TZ8)),
            (datetime(2023, 10, 1, tzinfo=TZ8), datetime(2024, 1, 1, tzinfo=TZ8)),
        ),
        (
            datetime(2026, 8, 31, 10, 0, tzinfo=TZ8),
            (datetime(2026, 7, 1, tzinfo=TZ8), datetime(2026, 10, 1, tzinfo=TZ8)),
            (datetime(2026, 4, 1, tzinfo=TZ8), datetime(2026, 7, 1, tzinfo=TZ8)),
        ),
        (
            datetime(2026, 12, 31, 23, 0, tzinfo=TZ8),
            (datetime(2026, 10, 1, tzinfo=TZ8), datetime(2027, 1, 1, tzinfo=TZ8)),
            (datetime(2026, 7, 1, tzinfo=TZ8), datetime(2026, 10, 1, tzinfo=TZ8)),
        ),
    ],
)
def test_date_window_quarters_across_boundaries(now_dt, this_q, last_q):
    assert date_window("本季度", now_dt) == this_q
    assert date_window("this quarter", now_dt) == this_q
    assert date_window("上季度", now_dt) == last_q
    assert date_window("last quarter", now_dt) == last_q


@pytest.mark.parametrize("year", [1970, 2025, 2026, 2100])
def test_date_window_four_digit_gregorian_year(year):
    start, end = date_window(str(year), NOW)
    assert start == datetime(year, 1, 1, tzinfo=TZ8)
    assert end == datetime(year + 1, 1, 1, tzinfo=TZ8)


@pytest.mark.parametrize(
    "hint",
    [
        "2026-04-01..2026-04-29",
        "2026-04-01 .. 2026-04-29",
        "2026-04-01 - 2026-04-29",
        "2026-04-01   -   2026-04-29",
        "2026-04-01至2026-04-29",
        "2026-04-01到2026-04-29",
        "2026-04-01 to 2026-04-29",
        "2026-04-01~2026-04-29",
        "2026-04-01—2026-04-29",
    ],
)
def test_date_window_iso_range_separators(hint):
    start, end = date_window(hint, NOW)
    assert start == datetime(2026, 4, 1, tzinfo=TZ8)
    assert end == datetime(2026, 4, 30, tzinfo=TZ8)


def test_date_window_half_open_matching_with_filter_spec():
    spec = FilterSpec.from_mapping({"date_hint": "最近7天"}, now=NOW)
    assert spec.matches({"date": (NOW - timedelta(days=7)).isoformat()})
    assert spec.matches({"date": (NOW - timedelta(seconds=1)).isoformat()})
    assert not spec.matches({"date": (NOW - timedelta(days=7, seconds=1)).isoformat()})
    assert not spec.matches({"date": NOW.isoformat()})


@pytest.mark.parametrize(
    "bad_hint",
    [
        "",
        "   ",
        "some day",
        "最近这段日子",
        "3月26日",
        "2月8日至14日",
        "2026-13-45",
        "2026-02-29",
        "2026-13",
        "2026-04-29..2026-04-01",
        "2026-04-29 - 2026-04-01",
        "2026-04-01-2026-04-29",
        "2026-04-01..2026-02-30",
        "最近0天",
        "最近366天",
        "近0天",
        "过去366天",
        "last 0 days",
        "past 366 days",
        "last_0_days",
        "past_366_days",
        "0d",
        "366d",
        "-7d",
        "最近0周",
        "最近53周",
        "last 0 weeks",
        "past 53 weeks",
        "last_0_weeks",
        "past_53_weeks",
        "1969",
        "2101",
        "0000",
        "9999",
        "last day",
        "最近2个月",
    ],
)
def test_date_window_rejects_invalid_or_ambiguous_inputs(bad_hint):
    with pytest.raises(InvalidDateHintError):
        date_window(bad_hint, NOW)


def test_read_email_page_and_thread_raise_invalid_page_offset_error():
    doc = {
        "email_id": "e1",
        "body": "0123456789",
        "chunks": [
            {
                "email_id": "e1",
                "chunk_id": "c0",
                "content": "0123456789",
                "metadata": {"email_id": "e1", "subject": "S", "date": "2026-04-29T00:00:00Z"},
            }
        ],
    }
    # Boundary start == len(text) remains valid
    at_end = read_email_page("e1", start=10, loader=lambda _: doc)
    assert at_end["body"] == "" and at_end["has_more"] is False
    with pytest.raises(InvalidPageOffsetError):
        read_email_page("e1", start=11, loader=lambda _: doc)
    with pytest.raises(InvalidPageOffsetError):
        read_email_page("e1", chunk_id="c0", start=11, loader=lambda _: doc)

    rows = [
        {
            "chunk_id": f"c{i}",
            "metadata": {
                "email_id": f"e{i}",
                "thread_id": "t1",
                "date": f"2026-04-2{i+1}T00:00:00Z",
            },
        }
        for i in range(2)
    ]
    thread_at_end = read_thread_evidence("t1", start=2, metadata_loader=lambda: (rows, "g1"))
    assert thread_at_end["items"] == [] and thread_at_end["has_more"] is False
    with pytest.raises(InvalidPageOffsetError):
        read_thread_evidence("t1", start=3, metadata_loader=lambda: (rows, "g1"))


def test_search_emails_default_limit_at_least_five_without_changing_rerank_top_n(monkeypatch):
    hits = [
        SimpleNamespace(
            email_id=f"e{i}",
            chunk_id=f"c{i}",
            content=f"body {i}",
            metadata={"subject": f"S{i}", "sender": "a@example.test", "date": "2026-04-28T00:00:00Z"},
            score=1.0 - i * 0.01,
        )
        for i in range(10)
    ]
    monkeypatch.setattr(tools_mod, "retrieve", lambda q, **kw: hits)
    monkeypatch.setattr(cfg, "RERANK_TOP_N", 3)

    default_page = tools_mod.search_emails(query="budget")
    assert cfg.RERANK_TOP_N == 3
    assert len(default_page["items"]) == 5

    explicit_page = tools_mod.search_emails(query="budget", limit=2)
    assert len(explicit_page["items"]) == 2

    monkeypatch.setattr(cfg, "RERANK_TOP_N", 7)
    larger_cfg_page = tools_mod.search_emails(query="budget")
    assert len(larger_cfg_page["items"]) == 7


def test_call_tool_returns_static_invalid_date_hint_without_leakage(monkeypatch):
    monkeypatch.setattr(
        tools_mod,
        "get_all_metadata",
        lambda: [{"metadata": {"email_id": "e1", "sender": "a@example.test", "date": "2026-04-28T00:00:00Z"}}],
    )
    canary = "PRIVATE_CANARY_DATE_HINT_XYZ"

    stats_err = tools_mod.call_tool("email_stats", {"date_hint": canary})
    assert stats_err["status"] == "error"
    assert stats_err["error_code"] == "invalid_date_hint"
    assert canary not in json.dumps(stats_err, ensure_ascii=False)
    assert '""' in stats_err["error"]

    search_err = tools_mod.call_tool("search_emails", {"query": "budget", "date_hint": canary})
    assert search_err["status"] == "error"
    assert search_err["error_code"] == "invalid_date_hint"
    assert canary not in json.dumps(search_err, ensure_ascii=False)
    assert search_err["error"] == stats_err["error"]

    # Even if an InvalidDateHintError carries sensitive text, call_tool never interpolates it.
    monkeypatch.setitem(
        tools_mod.TOOL_DISPATCH,
        "email_stats",
        lambda **kw: (_ for _ in ()).throw(InvalidDateHintError("SECRET_EXCEPTION_LEAK")),
    )
    direct_err = tools_mod.call_tool("email_stats", {})
    assert direct_err["error_code"] == "invalid_date_hint"
    assert "SECRET_EXCEPTION_LEAK" not in json.dumps(direct_err, ensure_ascii=False)
    assert direct_err["error"] == stats_err["error"]


def test_call_tool_returns_static_invalid_page_offset_without_leakage(monkeypatch):
    monkeypatch.setattr(
        tools_mod,
        "get_indexed_email",
        lambda eid: {
            "email_id": eid,
            "body": "SENSITIVE_BODY_CANARY",
            "chunks": [{"email_id": eid, "chunk_id": "c0", "content": "SENSITIVE_BODY_CANARY", "metadata": {}}],
        },
    )
    email_err = tools_mod.call_tool("get_email", {"email_id": "e1", "start": 999})
    assert email_err["status"] == "error"
    assert email_err["error_code"] == "invalid_page_offset"
    assert "start=0" in email_err["error"]
    assert "next_start" in email_err["error"]
    assert "SENSITIVE_BODY_CANARY" not in json.dumps(email_err, ensure_ascii=False)

    monkeypatch.setattr(
        tools_mod,
        "read_thread_evidence",
        lambda *a, **kw: (_ for _ in ()).throw(InvalidPageOffsetError("SECRET_THREAD_CANARY")),
    )
    thread_err = tools_mod.call_tool("get_thread", {"thread_id": "t1", "start": 99})
    assert thread_err["status"] == "error"
    assert thread_err["error_code"] == "invalid_page_offset"
    assert "SECRET_THREAD_CANARY" not in json.dumps(thread_err, ensure_ascii=False)
    assert thread_err["error"] == email_err["error"]


def test_call_tool_email_stats_accepts_new_relative_date_hints(monkeypatch):
    import core.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "_now", lambda: NOW)
    rows = [
        {"metadata": {"email_id": "recent_1", "sender": "a@example.test", "date": "2026-04-25T10:00:00+08:00"}},
        {"metadata": {"email_id": "old_1", "sender": "b@example.test", "date": "2026-03-01T10:00:00+08:00"}},
    ]
    monkeypatch.setattr(tools_mod, "get_all_metadata", lambda: rows)

    res = tools_mod.call_tool("email_stats", {"date_hint": "最近7天"})
    assert res["status"] == "success"
    assert res["data"]["total_emails"] == 1

    res_range = tools_mod.call_tool("email_stats", {"date_hint": "2026-03-01..2026-04-29"})
    assert res_range["status"] == "success"
    assert res_range["data"]["total_emails"] == 2
