"""Comprehensive offline tests for chronological recency retrieval (Case A)
and brand/service sender handling with strict fail-closed invariants (Case B).
"""
from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
import numpy as np
import pytest

chromadb = pytest.importorskip("chromadb")
from chromadb.config import Settings

import agents.coordinator as coord_mod
import api.main as api
from api.sessions import SessionStore
import config.settings as cfg
from core import (
    embedder as db,
    generator as generator_mod,
    index_manifest as manifests,
    pipeline as pipeline_mod,
    retriever,
)
from core.filters import (
    FilterCoverageError,
    FilterSpec,
    detect_query_brand,
    detect_recency_request,
    expand_sender_terms,
    is_brand_mail_inquiry,
    is_brand_or_service_sender,
    sanitize_extracted_filters,
)
from frontend.client import StreamAccumulator
from models.schemas import EmailChunk

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_TIME = datetime(2026, 12, 5, 2, 30, 0, tzinfo=timezone(timedelta(hours=8)))


def _deterministic_vec(text: str) -> list[float]:
    """Deterministic unit vector that deliberately aligns bait text with recency queries."""
    lowered = text.lower()
    if "最近一封邮件" in lowered or "这封电子邮件" in lowered or "从收件箱查找" in lowered:
        raw = np.array([10.0, 1.0, 0.1, 0.1], dtype=np.float64)
    elif "app store" in lowered or "apple" in lowered or "订阅" in lowered or "收据" in lowered:
        raw = np.array([0.1, 10.0, 1.0, 0.1], dtype=np.float64)
    elif "acme cloud" in lowered or "账单" in lowered:
        raw = np.array([0.1, 0.1, 10.0, 1.0], dtype=np.float64)
    else:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = np.array([digest[i] + 1.0 for i in range(4)], dtype=np.float64)
    return (raw / np.linalg.norm(raw)).tolist()


def _make_email_chunks(
    email_id: str,
    subject: str,
    body_parts: list[str],
    *,
    sender: str,
    sender_name: str = "",
    date: str,
    labels: list[str] | None = None,
    label_names: list[str] | None = None,
) -> list[EmailChunk]:
    full_text = f"Subject: {subject}\n\n" + "\n\n".join(body_parts)
    source_sha = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
    chunks: list[EmailChunk] = []
    cursor = 0
    for idx, part in enumerate(body_parts):
        content = f"Subject: {subject}\n\n{part}" if idx == 0 else part
        start = full_text.index(content, cursor)
        end = start + len(content)
        cursor = end
        meta = {
            "subject": subject,
            "sender": sender,
            "sender_name": sender_name,
            "date": date,
            "labels": json.dumps(labels or ["INBOX"], ensure_ascii=False),
            "label_names": json.dumps(label_names or [], ensure_ascii=False),
            "thread_id": f"thread-{email_id}",
            "message_id": f"msg-{email_id}",
            "in_reply_to": "",
            "source_start": start,
            "source_end": end,
            "source_length": len(full_text),
            "source_sha256": source_sha,
        }
        chunks.append(
            EmailChunk(
                chunk_id=f"{email_id}_chunk_{idx}",
                email_id=email_id,
                chunk_index=idx,
                content=content,
                metadata=meta,
            )
        )
    return chunks


def _reply(content: str, *, finish: str = "stop"):
    return NS(
        choices=[
            NS(
                finish_reason=finish,
                message=NS(
                    content=content,
                    reasoning_content=None,
                    tool_calls=None,
                    refusal=None,
                ),
            )
        ]
    )


def _delta(content: str | None = None, *, finish: str | None = None):
    return NS(
        choices=[
            NS(
                delta=NS(
                    content=content,
                    reasoning_content=None,
                    refusal=None,
                    tool_calls=None,
                ),
                finish_reason=finish,
            )
        ]
    )


class _FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self.closed = 0

    def __iter__(self):
        yield from self._chunks

    def close(self):
        self.closed += 1


def _mock_client(return_value):
    return NS(chat=NS(completions=NS(create=Mock(return_value=return_value))))


def _parse_sse(response) -> dict:
    assert response.status_code == 200, response.text
    events = []
    done = False
    acc = StreamAccumulator()
    for line in response.text.splitlines():
        if not line.startswith("data: "):
            continue
        raw = line[6:]
        if raw == "[DONE]":
            done = True
            acc.feed("[DONE]")
            continue
        payload = json.loads(raw)
        events.append(payload)
        acc.feed(payload)
    terminal = next((ev for ev in reversed(events) if "metadata" in ev), None)
    return {
        "events": events,
        "tokens": [ev["token"] for ev in events if "token" in ev],
        "intents": [ev["intent"] for ev in events if "intent" in ev],
        "terminal": terminal,
        "done": done,
        "result": acc.result(),
    }


@pytest.fixture
def real_mailbox_env(tmp_path, monkeypatch):
    """Isolated Chroma + SQLite sidecar replicating the real 163 mailbox cases."""
    persist_dir = str(tmp_path / "chroma")
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", persist_dir)
    monkeypatch.setattr(cfg, "CHROMA_COLLECTION", "emails")
    monkeypatch.setattr(cfg, "EMBEDDING_MODEL_REVISION", "recency-test-v1", raising=False)
    monkeypatch.setattr(cfg, "EMBEDDING_DIMENSION", 4, raising=False)
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)
    monkeypatch.setattr(cfg, "ENABLE_QUERY_REWRITE", False)
    monkeypatch.setattr(cfg, "ENABLE_UNIFIED_QUERY_PLANNER", True, raising=False)
    monkeypatch.setattr(cfg, "RETRIEVAL_TIMEZONE", "")
    monkeypatch.setattr(cfg, "RETRIEVAL_TIMEZONE_OFFSET_HOURS", 8)
    monkeypatch.setattr(cfg, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(cfg, "API_OWNER_ID", "local")
    monkeypatch.setattr(cfg, "ENABLE_CONTEXT_SUMMARY", False)
    monkeypatch.setattr(cfg, "ENABLE_CONTEXT_CANDIDATES", False)
    monkeypatch.setattr(cfg, "DEEPSEEK_MODEL", "deepseek-v4-flash")
    monkeypatch.setattr(cfg, "DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(cfg, "DEEPSEEK_THINKING_MODE", "disabled", raising=False)
    monkeypatch.setattr(cfg, "LLM_ROUTER_MODEL", "", raising=False)
    monkeypatch.setattr(cfg, "MODEL_REVISION", None, raising=False)
    monkeypatch.setattr(cfg, "MODEL_CONTEXT_PROFILES", {}, raising=False)
    monkeypatch.setattr(cfg, "AGENT_RUN_TIMEOUT", 60.0)
    monkeypatch.setattr(cfg, "LLM_TIMEOUT", 30)

    store = SessionStore(path=tmp_path / "sessions.sqlite3")
    monkeypatch.setattr(api, "sessions", store)

    client = chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    monkeypatch.setattr(db, "_get_client", lambda: client)
    monkeypatch.setattr(db, "_collection", None)
    monkeypatch.setattr(db, "_collection_key", None)
    monkeypatch.setattr(db, "resolved_model_revision", lambda: "recency-test-v1")
    monkeypatch.setattr(db, "embed_texts", lambda texts: [_deterministic_vec(t) for t in texts])
    manifests.clear_manifest_cache()
    db.clear_query_embedding_cache()
    retriever.invalidate_bm25_cache()

    chunks: list[EmailChunk] = []
    # 1. Newest email (UTC 2026-12-04T17:07:17+00:00 == 2026-12-05T01:07:17+08:00), multi-chunk.
    chunks.extend(
        _make_email_chunks(
            "cocoduck_latest",
            "COCODUCK-你的套餐已经过期了",
            [
                "您好，您的 COCODUCK 套餐已于今日到期，请及时续费以恢复服务。",
                "第二段续费说明：登录控制台点击套餐续费即可立即恢复节点连接。",
            ],
            sender="notify@cocoduck.cc",
            sender_name="COCODUCK",
            date="2026-12-04T17:07:17+00:00",
            labels=["INBOX"],
        )
    )
    # 2. Semantic/BM25 bait email from 2 days earlier mentioning "最近一封邮件" / "这封电子邮件" AND "App Store" in footer!
    chunks.extend(
        _make_email_chunks(
            "openai_bait",
            "从收件箱查找这封电子邮件：探索新功能",
            [
                "最近一封邮件提示：从收件箱查找这封电子邮件即可了解 ChatGPT 最新更新。Download on the App Store.",
            ],
            sender="noreply@openai.com",
            sender_name="OpenAI",
            date="2026-12-02T09:00:00+00:00",
            labels=["INBOX", "PROMO"],
        )
    )
    # 3. Scoped sender newer + older emails (张三)
    chunks.extend(
        _make_email_chunks(
            "zhangsan_new",
            "Q4 交付进度更新",
            ["张三最新汇报：Q4 核心交付已全部通过验收，计划下周一上线。"],
            sender="zhangsan@corp.test",
            sender_name="张三",
            date="2026-12-01T14:30:00+08:00",
            labels=["INBOX", "WORK"],
            label_names=["财务"],
        )
    )
    chunks.extend(
        _make_email_chunks(
            "zhangsan_old",
            "合同评审初稿",
            ["张三早先发来的合同初稿，请核对付款条款。"],
            sender="zhangsan@corp.test",
            sender_name="张三",
            date="2026-11-28T10:00:00+08:00",
            labels=["INBOX", "WORK"],
        )
    )
    # 4. Real 163 Apple / App Store emails inside 14-day window (2026-11-30)
    chunks.extend(
        _make_email_chunks(
            "apple_receipt",
            "Apple 提供的收据",
            ["感谢您在 App Store 购买订阅，订单号 M99123，合计 ¥68.00。"],
            sender="no_reply@email.apple.com",
            sender_name="Apple",
            date="2026-11-30T10:00:00+00:00",
            labels=["INBOX"],
            label_names=["财务"],
        )
    )
    chunks.extend(
        _make_email_chunks(
            "apple_sub",
            "你的订阅已确认",
            ["您已成功确认月度会员续订，下次扣款日期为 2026 年 12 月 30 日。"],
            sender="no_reply@email.apple.com",
            sender_name="Apple",
            date="2026-11-30T08:00:00+00:00",
            labels=["INBOX"],
        )
    )
    # 5. Apple email OUTSIDE 14-day window (must ALWAYS be excluded by date_hint="最近")
    chunks.extend(
        _make_email_chunks(
            "apple_old_outside",
            "Apple 提供的收据",
            ["App Store 十月历史收据，订单号 M10001，合计 ¥30.00。"],
            sender="no_reply@email.apple.com",
            sender_name="Apple",
            date="2026-10-15T10:00:00+00:00",
            labels=["INBOX"],
        )
    )
    # 6. Unknown brand/service email (Acme Cloud from noreply@acmecorp.com) inside + outside window
    chunks.extend(
        _make_email_chunks(
            "acme_recent",
            "Acme Cloud 十一月账单",
            ["您的 Acme Cloud 托管服务账单已生成，金额 $49.00。"],
            sender="noreply@acmecorp.com",
            sender_name="Billing",
            date="2026-11-29T12:00:00+00:00",
            labels=["INBOX"],
        )
    )
    chunks.extend(
        _make_email_chunks(
            "acme_old_outside",
            "Acme Cloud 十月账单",
            ["您的 Acme Cloud 十月历史账单，金额 $49.00。"],
            sender="noreply@acmecorp.com",
            sender_name="Billing",
            date="2026-10-10T12:00:00+00:00",
            labels=["INBOX"],
        )
    )
    # 7. Email mentioning 张三 and 李四 in body (NOT sent by 李四!) for fail-closed person test
    chunks.extend(
        _make_email_chunks(
            "body_mentions_lisi",
            "项目评审抄送通知",
            ["请抄送李四和张三核对本周发票明细。"],
            sender="pm@corp.test",
            sender_name="项目管理",
            date="2026-12-03T11:00:00+08:00",
            labels=["INBOX"],
        )
    )

    db.index_chunks(chunks, replace=True)
    try:
        yield client
    finally:
        retriever.invalidate_bm25_cache()
        db.clear_query_embedding_cache()
        manifests.clear_manifest_cache()
        client.close()


# ── 1. Case A: Chronological / Recency Retrieval ─────────────────────────────


def test_pure_recency_single_latest_beats_semantic_bait_and_returns_leading_chunks(
    real_mailbox_env, monkeypatch
):
    monkeypatch.setattr(
        pipeline_mod,
        "hybrid_search",
        Mock(side_effect=AssertionError("Pure recency must bypass hybrid_search")),
    )
    monkeypatch.setattr(
        pipeline_mod,
        "rerank",
        Mock(side_effect=AssertionError("Pure recency must bypass reranker")),
    )

    # Exact failing planner payload from the real 163 mailbox bug report!
    diag = {}
    results = pipeline_mod.retrieve(
        "最近一封邮件说的是什么？",
        filters={"query": "最近一封邮件", "sender": "", "date_hint": "最近", "labels": []},
        reference_time=REF_TIME,
        diagnostics=diag,
    )
    assert len(results) == 2  # Both leading chunks (0 & 1) of cocoduck_latest within top_n=3
    assert [r.email_id for r in results] == ["cocoduck_latest", "cocoduck_latest"]
    assert [r.chunk_id for r in results] == ["cocoduck_latest_chunk_0", "cocoduck_latest_chunk_1"]
    assert "COCODUCK-你的套餐已经过期了" in results[0].content
    assert "第二段续费说明" in results[1].content
    assert diag["retrieval_mode"] == "chronological"
    assert diag["recency_count"] == 1
    assert diag["reranker"] == {"status": "skipped", "reason": "chronological_recency"}
    assert diag["status"] == "ok"


@pytest.mark.parametrize(
    "query",
    ["最新的一封邮件", "刚收到的邮件内容", "latest email", "What did the newest email say?"],
)
def test_pure_recency_single_variants_return_exact_newest_email(real_mailbox_env, query):
    results = pipeline_mod.retrieve(query, filters={}, top_n=1, reference_time=REF_TIME)
    assert len(results) == 1
    assert results[0].email_id == "cocoduck_latest"
    assert results[0].chunk_id == "cocoduck_latest_chunk_0"


@pytest.mark.parametrize("query", ["最新3封邮件是什么", "most recent 3 emails"])
def test_pure_recency_latest_n_returns_strict_chronological_desc_deduped_per_email(
    real_mailbox_env, query
):
    results = pipeline_mod.retrieve(query, filters={}, reference_time=REF_TIME)
    # Strict UTC DESC order:
    # 1. cocoduck_latest (2026-12-04T17:07:17Z)
    # 2. body_mentions_lisi (2026-12-03T03:00:00Z / 2026-12-03T11:00:00+08:00)
    # 3. openai_bait (2026-12-02T09:00:00Z)
    assert [r.email_id for r in results] == ["cocoduck_latest", "body_mentions_lisi", "openai_bait"]
    assert [r.chunk_id for r in results] == [
        "cocoduck_latest_chunk_0",
        "body_mentions_lisi_chunk_0",
        "openai_bait_chunk_0",
    ]
    assert results[0].score > results[1].score > results[2].score > 0


def test_pure_recency_latest_5_exceeds_default_rerank_top_n_but_respects_explicit_top_n(
    real_mailbox_env,
):
    # Default top_n=None (cfg.RERANK_TOP_N=3) still returns all 5 requested latest emails.
    five = pipeline_mod.retrieve("最新5封邮件", filters={}, reference_time=REF_TIME)
    assert [r.email_id for r in five] == [
        "cocoduck_latest",
        "body_mentions_lisi",
        "openai_bait",
        "zhangsan_new",
        "apple_receipt",
    ]
    # Explicit top_n=2 is strictly respected.
    capped = pipeline_mod.retrieve("最新5封邮件", filters={}, top_n=2, reference_time=REF_TIME)
    assert [r.email_id for r in capped] == ["cocoduck_latest", "body_mentions_lisi"]


def test_scoped_recency_respects_sender_date_and_label_filters(real_mailbox_env):
    # Scoped by sender
    zs = pipeline_mod.retrieve(
        "张三最近一封邮件",
        filters={"query": "最近一封邮件", "sender": "张三", "date_hint": "", "labels": []},
        reference_time=REF_TIME,
    )
    assert [r.email_id for r in zs] == ["zhangsan_new"]

    # Scoped by today in UTC+8 (2026-12-05: cocoduck_latest is 2026-12-05T01:07:17+08:00!)
    today = pipeline_mod.retrieve(
        "今天最新一封邮件",
        filters={"query": "最新一封邮件", "sender": "", "date_hint": "今天", "labels": []},
        reference_time=REF_TIME,
    )
    assert [r.email_id for r in today] == ["cocoduck_latest", "cocoduck_latest"]

    # Scoped by a day with zero emails -> empty, NEVER leaks older mail
    empty_day = pipeline_mod.retrieve(
        "昨天最新一封邮件",
        filters={"query": "最新一封邮件", "sender": "", "date_hint": "昨天", "labels": []},
        reference_time=REF_TIME,
    )
    assert empty_day == []

    # Scoped by label ("财务" has zhangsan_new on 12-01 and apple_receipt on 11-30)
    lbl = pipeline_mod.retrieve(
        "标签为财务的最新一封邮件",
        filters={"query": "最新一封邮件", "sender": "", "date_hint": "", "labels": ["财务"]},
        reference_time=REF_TIME,
    )
    assert [r.email_id for r in lbl] == ["zhangsan_new"]


def test_chronological_tie_breaking_mixed_naive_and_invalid_dates_plus_legacy_parity(
    tmp_path, monkeypatch
):
    persist_dir = str(tmp_path / "chroma_tie")
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", persist_dir)
    monkeypatch.setattr(cfg, "CHROMA_COLLECTION", "emails")
    monkeypatch.setattr(cfg, "EMBEDDING_MODEL_REVISION", "tie-v1", raising=False)
    monkeypatch.setattr(cfg, "EMBEDDING_DIMENSION", 4, raising=False)
    client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
    monkeypatch.setattr(db, "_get_client", lambda: client)
    monkeypatch.setattr(db, "_collection", None)
    monkeypatch.setattr(db, "_collection_key", None)
    monkeypatch.setattr(db, "resolved_model_revision", lambda: "tie-v1")
    monkeypatch.setattr(db, "embed_texts", lambda texts: [_deterministic_vec(t) for t in texts])
    manifests.clear_manifest_cache()
    db.clear_query_embedding_cache()
    try:
        chunks = [
            *_make_email_chunks("e_same_a", "A", ["body a"], sender="a@test", date="2026-12-04T10:00:00+00:00"),
            *_make_email_chunks("e_same_b", "B", ["body b"], sender="b@test", date="2026-12-04T18:00:00+08:00"),
            *_make_email_chunks("e_naive_newer", "N", ["body n"], sender="n@test", date="2026-12-04T19:00:00"),
            *_make_email_chunks("e_invalid", "X", ["body x"], sender="x@test", date="not-a-date"),
        ]
        db.index_chunks(chunks, replace=True)
        tz8 = timezone(timedelta(hours=8))

        sidecar_order = [
            row["email_id"]
            for row in db.get_recent_chunks(limit_emails=4, tz=tz8)
        ]
        # e_naive_newer is 19:00+08:00 == 11:00Z (newest), then tie at 10:00Z broken by email_id DESC, then invalid last.
        assert sidecar_order == ["e_naive_newer", "e_same_b", "e_same_a", "e_invalid"]

        # Force fallback path (no sidecar) and verify 100% identical ordering.
        monkeypatch.setattr(db, "_ensure_sidecar", lambda *a, **kw: None)
        fallback_order = [
            row["email_id"]
            for row in db.get_recent_chunks(limit_emails=4, tz=tz8)
        ]
        assert fallback_order == sidecar_order
    finally:
        manifests.clear_manifest_cache()
        db.clear_query_embedding_cache()
        client.close()


def test_chronological_upgrades_subject_only_table_header_to_body_chunk(tmp_path, monkeypatch):
    persist_dir = str(tmp_path / "chroma_tbl")
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", persist_dir)
    monkeypatch.setattr(cfg, "CHROMA_COLLECTION", "emails")
    monkeypatch.setattr(cfg, "EMBEDDING_MODEL_REVISION", "tbl-v1", raising=False)
    monkeypatch.setattr(cfg, "EMBEDDING_DIMENSION", 4, raising=False)
    client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
    monkeypatch.setattr(db, "_get_client", lambda: client)
    monkeypatch.setattr(db, "_collection", None)
    monkeypatch.setattr(db, "_collection_key", None)
    monkeypatch.setattr(db, "resolved_model_revision", lambda: "tbl-v1")
    monkeypatch.setattr(db, "embed_texts", lambda texts: [_deterministic_vec(t) for t in texts])
    manifests.clear_manifest_cache()
    try:
        header = "Subject: Monthly Receipt\n\n"
        body = "Subscription Total: $27.00"
        full = header + body
        common = {
            "subject": "Monthly Receipt",
            "sender": "billing@service.test",
            "date": "2026-12-04T20:00:00+00:00",
            "source_length": len(full),
            "source_sha256": hashlib.sha256(full.encode("utf-8")).hexdigest(),
        }
        db.index_chunks(
            [
                EmailChunk(
                    chunk_id="tbl_0",
                    email_id="tbl_mail",
                    chunk_index=0,
                    content=header,
                    metadata={**common, "source_start": 0, "source_end": len(header)},
                ),
                EmailChunk(
                    chunk_id="tbl_1",
                    email_id="tbl_mail",
                    chunk_index=1,
                    content=body,
                    metadata={**common, "source_start": len(header), "source_end": len(full)},
                ),
            ],
            replace=True,
        )
        out = pipeline_mod.retrieve("最近一封邮件说的是什么？", filters={}, top_n=1, reference_time=REF_TIME)
        assert [r.chunk_id for r in out] == ["tbl_1"]
        assert "Subscription Total" in out[0].content
    finally:
        manifests.clear_manifest_cache()
        client.close()


def test_sanitize_extracted_filters_clears_generic_recent_only_on_pure_recency():
    # Pure recency query: generic "最近" cleared so older mailboxes still return their newest mail.
    cleaned = sanitize_extracted_filters(
        {"query": "最近一封邮件", "sender": "", "date_hint": "最近", "labels": []},
        "最近一封邮件说的是什么？",
        now=REF_TIME,
    )
    assert cleaned["date_hint"] == ""

    # Explicit calendar window on recency query: strictly kept!
    scoped_day = sanitize_extracted_filters(
        {"query": "最新一封邮件", "sender": "", "date_hint": "今天", "labels": []},
        "今天最新一封邮件",
        now=REF_TIME,
    )
    assert scoped_day["date_hint"] == "今天"

    # Topical query with "最近": strictly kept!
    topical = sanitize_extracted_filters(
        {"query": "面试", "sender": "", "date_hint": "最近", "labels": []},
        "最近关于面试的邮件",
        now=REF_TIME,
    )
    assert topical["date_hint"] == "最近"


# ── 2. Topical Queries MUST NOT Be Hijacked ──────────────────────────────────


@pytest.mark.parametrize(
    "query,search_query,filters",
    [
        ("最近半个月有收到app store的信件吗？", "App Store 信件", {"date_hint": "最近"}),
        ("最近关于面试的邮件", "面试", {"date_hint": "最近"}),
        ("最近的发票邮件", "发票", {"date_hint": "最近"}),
        ("最近一周的发票", "发票", {"date_hint": "最近"}),
        ("最新一封关于预算的邮件", "预算", {}),
        ("张三发来的最新一封合同邮件", "合同", {"sender": "张三"}),
        ("最近一封说了什么？", "星舟项目 最新一封邮件", {}),
        ("今天发来的邮件", "今天发来的邮件", {"date_hint": "今天"}),
        ("最近有什么重要邮件需要我关注？", "重要邮件", {"date_hint": "最近"}),
        ("Open the full email for the latest reimbursement request.", "latest reimbursement", {}),
    ],
)
def test_topical_queries_are_never_hijacked_into_chronological_mode(query, search_query, filters):
    assert detect_recency_request(query, search_query=search_query, filters=filters) is None


def test_all_gold_eval_datasets_have_zero_recency_hijacks():
    datasets = [
        (REPO_ROOT / "data" / "ragas_testset.json", "question"),
        (REPO_ROOT / "data" / "agent_testset.json", "task"),
        (REPO_ROOT / "data" / "portfolio_demo" / "cases.json", "query"),
    ]
    for path, field in datasets:
        rows = json.loads(path.read_text(encoding="utf-8"))
        hijacked = [row[field] for row in rows if detect_recency_request(row[field]) is not None]
        assert hijacked == [], f"Unexpected recency hijack in {path.name}: {hijacked}"


# ── 3. Case B: Brand/Service Sender Handling & Strict Fail-Closed Invariants ─


def test_brand_sender_app_store_hits_apple_emails_with_sidecar_parity_and_date_bounds(
    real_mailbox_env,
):
    # Stubborn planner outputs sender="App Store", date_hint="最近"
    scope = FilterSpec.from_mapping({"sender": "App Store", "date_hint": "最近"}, now=REF_TIME)
    assert "apple" in scope.sender_terms

    # Exact parity across FilterSpec, sidecar vector search, FTS5 BM25, get_filtered_chunks, get_recent_chunks
    vec_eids = {r["email_id"] for r in db.search_similar("App Store 收据", top_k=10, filters=scope)}
    fts_eids = {r.email_id for r in retriever.bm25_search("App Store 收据 订阅", top_k=10, filters=scope)}
    flt_eids = {r["metadata"]["email_id"] for r in db.get_filtered_chunks(scope)}
    rec_eids = {r["email_id"] for r in db.get_recent_chunks(limit_emails=10, filters=scope, tz=REF_TIME.tzinfo)}
    assert vec_eids == flt_eids == rec_eids == {"apple_receipt", "apple_sub"}
    assert fts_eids == {"apple_receipt", "apple_sub"}

    # Full retrieve() returns BOTH 2026-11-30 Apple emails and EXCLUDES the 2026-10-15 email & OpenAI footer!
    diag = {}
    out = pipeline_mod.retrieve(
        "最近半个月有收到app store的信件吗？",
        filters={"query": "App Store 信件", "sender": "App Store", "date_hint": "最近", "labels": []},
        reference_time=REF_TIME,
        diagnostics=diag,
    )
    assert {r.email_id for r in out} == {"apple_receipt", "apple_sub"}
    assert "apple_old_outside" not in {r.email_id for r in out}
    assert "openai_bait" not in {r.email_id for r in out}
    assert "retrieval_mode" not in diag  # Did NOT hijack into blind chronological mode!


def test_prompt_compliant_empty_sender_brand_query_prioritizes_direct_apple_headers_over_footer_bait(
    real_mailbox_env,
):
    # Prompt-compliant planner leaves sender="" and keeps "App Store" in query!
    assert detect_query_brand("最近半个月有收到app store的信件吗？") == "app store"
    assert is_brand_mail_inquiry("最近半个月有收到app store的信件吗？", "app store")

    diag = {}
    out = pipeline_mod.retrieve(
        "最近半个月有收到app store的信件吗？",
        filters={"query": "App Store 信件", "sender": "", "date_hint": "最近", "labels": []},
        top_n=2,
        reference_time=REF_TIME,
        diagnostics=diag,
    )
    # Direct Apple From-header emails ("Apple 提供的收据" & "你的订阅已确认") occupy Top 2,
    # beating the OpenAI promo email whose footer says "Download on the App Store"!
    assert {r.email_id for r in out} == {"apple_receipt", "apple_sub"}
    assert "apple_old_outside" not in {r.email_id for r in out}
    assert diag["brand_header_supplement"] == {"brand": "app store", "header_hit_count": 2}


def test_unknown_service_sender_zero_hit_fallback_enforces_date_window_and_literal_evidence(
    real_mailbox_env,
):
    # "Acme Cloud" is NOT in the curated alias map, but is recognized as a service sender ("cloud").
    assert is_brand_or_service_sender("Acme Cloud") is True

    # Finds the recent 2026-11-29 Acme Cloud invoice from noreply@acmecorp.com while excluding 2026-10-10!
    diag = {}
    hits = pipeline_mod.retrieve(
        "最近半个月有收到 Acme Cloud 的账单吗？",
        filters={"query": "账单", "sender": "Acme Cloud", "date_hint": "最近", "labels": []},
        reference_time=REF_TIME,
        diagnostics=diag,
    )
    assert [r.email_id for r in hits] == ["acme_recent"]
    assert diag["sender_fallback"]["triggered"] is True

    # Non-existent service sender: literal evidence gate MUST still return [] (zero hallucinations)!
    diag_empty = {}
    empty = pipeline_mod.retrieve(
        "最近半个月有收到 Ghost Cloud 的账单吗？",
        filters={"query": "账单", "sender": "Ghost Cloud", "date_hint": "最近", "labels": []},
        reference_time=REF_TIME,
        diagnostics=diag_empty,
    )
    assert empty == []
    assert diag_empty["sender_fallback"]["candidate_count"] == 0


@pytest.mark.parametrize(
    "strict_sender",
    [
        "foo@bar.com",
        "appstore@email.apple.com",
        "appstore.com",
        "李四",
        "nobody",
        "missing",
        "John Smith",
    ],
)
def test_explicit_addresses_domains_and_person_names_remain_strictly_fail_closed(
    real_mailbox_env, strict_sender
):
    assert is_brand_or_service_sender(strict_sender) is False
    assert expand_sender_terms(strict_sender) == (strict_sender.lower(),)

    # Even though "李四" appears inside body_mentions_lisi's body, sender="李四" MUST NOT match it!
    diag = {}
    out = pipeline_mod.retrieve(
        f"找一下 {strict_sender} 发来的发票邮件",
        filters={"query": "发票", "sender": strict_sender, "date_hint": "", "labels": []},
        reference_time=REF_TIME,
        diagnostics=diag,
    )
    assert out == []
    assert "sender_fallback" not in diag


def test_brand_sender_dst_fail_closed_parity(tmp_path, monkeypatch):
    persist_dir = str(tmp_path / "chroma_dst")
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", persist_dir)
    monkeypatch.setattr(cfg, "CHROMA_COLLECTION", "emails")
    monkeypatch.setattr(cfg, "EMBEDDING_MODEL_REVISION", "dst-v1", raising=False)
    monkeypatch.setattr(cfg, "EMBEDDING_DIMENSION", 4, raising=False)
    client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
    monkeypatch.setattr(db, "_get_client", lambda: client)
    monkeypatch.setattr(db, "_collection", None)
    monkeypatch.setattr(db, "_collection_key", None)
    monkeypatch.setattr(db, "resolved_model_revision", lambda: "dst-v1")
    monkeypatch.setattr(db, "embed_texts", lambda texts: [_deterministic_vec(t) for t in texts])
    manifests.clear_manifest_cache()
    try:
        db.index_chunks(
            _make_email_chunks(
                "apple_ambig",
                "Apple 提供的收据",
                ["App Store receipt"],
                sender="no_reply@email.apple.com",
                sender_name="Apple",
                date="2026-11-01T01:30:00",  # Ambiguous fall-back in America/New_York
            ),
            replace=True,
        )
        ny = ZoneInfo("America/New_York")
        scope = FilterSpec.from_mapping(
            {"sender": "App Store", "date_hint": "2026-09-10"},
            now=datetime(2026, 9, 10, 12, tzinfo=ny),
        )
        with pytest.raises(FilterCoverageError):
            db.get_recent_chunks(limit_emails=3, filters=scope, tz=ny)
    finally:
        manifests.clear_manifest_cache()
        client.close()


# ── 4. End-to-End /chat and /chat/stream + GENERAL + Context Header ──────────


@pytest.mark.parametrize("endpoint", ["/chat", "/chat/stream"])
def test_chat_and_stream_case_a_recency_end_to_end_with_evidence(real_mailbox_env, monkeypatch, endpoint):
    monkeypatch.setattr(pipeline_mod, "_now", lambda: REF_TIME)
    planner = _mock_client(
        _reply('{"intent":"retrieve","query":"最近一封邮件","sender":"","date_hint":"最近","labels":[]}')
    )
    answer_text = "最近一封邮件来自 COCODUCK，提示您的套餐已经过期，请及时续费[cocoduck_latest#cocoduck_latest_chunk_0]。"
    if endpoint == "/chat":
        gen = _mock_client(_reply(answer_text))
    else:
        gen = _mock_client(_FakeStream([_delta(answer_text), _delta(None, finish="stop")]))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner)
    monkeypatch.setattr(generator_mod, "_get_client", lambda: gen)

    resp = TestClient(api.app).post(
        endpoint,
        json={"query": "最近一封邮件说的是什么？", "session_id": f"recency-{endpoint.replace('/', '_')}"},
    )
    if endpoint == "/chat":
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["intent"] == "retrieve"
        assert "COCODUCK" in data["answer"]
        assert [s["email_id"] for s in data["sources"]] == ["cocoduck_latest", "cocoduck_latest"]
        assert data["metadata"]["model_visible_evidence"][0]["email_id"] == "cocoduck_latest"
    else:
        parsed = _parse_sse(resp)
        assert parsed["done"] is True
        assert parsed["intents"] == ["retrieve"]
        assert "COCODUCK" in parsed["result"]["answer"]
        assert [s["email_id"] for s in parsed["terminal"]["sources"]] == ["cocoduck_latest", "cocoduck_latest"]
        assert parsed["terminal"]["metadata"]["model_visible_evidence"][0]["email_id"] == "cocoduck_latest"


@pytest.mark.parametrize("endpoint", ["/chat", "/chat/stream"])
@pytest.mark.parametrize("planner_sender", ["App Store", ""])
def test_chat_and_stream_case_b_brand_app_store_end_to_end(
    real_mailbox_env, monkeypatch, endpoint, planner_sender
):
    monkeypatch.setattr(pipeline_mod, "_now", lambda: REF_TIME)
    planner_payload = json.dumps(
        {
            "intent": "retrieve",
            "query": "App Store 信件",
            "sender": planner_sender,
            "date_hint": "最近",
            "labels": [],
        },
        ensure_ascii=False,
    )
    planner = _mock_client(_reply(planner_payload))
    answer_text = "有两封来自 Apple 的相关邮件：Apple 提供的收据[apple_receipt#apple_receipt_chunk_0]和你的订阅已确认[apple_sub#apple_sub_chunk_0]。"
    if endpoint == "/chat":
        gen = _mock_client(_reply(answer_text))
    else:
        gen = _mock_client(_FakeStream([_delta(answer_text), _delta(None, finish="stop")]))
    monkeypatch.setattr(coord_mod, "_get_client", lambda: planner)
    monkeypatch.setattr(generator_mod, "_get_client", lambda: gen)

    sid = f"brand-{endpoint.replace('/', '_')}-{planner_sender or 'empty'}"
    resp = TestClient(api.app).post(
        endpoint,
        json={"query": "最近半个月有收到app store的信件吗？", "session_id": sid},
    )
    if endpoint == "/chat":
        assert resp.status_code == 200, resp.text
        data = resp.json()
        source_eids = {s["email_id"] for s in data["sources"]}
        assert {"apple_receipt", "apple_sub"}.issubset(source_eids)
        assert "apple_old_outside" not in source_eids
        evidence_eids = {ref["email_id"] for ref in data["metadata"]["model_visible_evidence"]}
        assert {"apple_receipt", "apple_sub"}.issubset(evidence_eids)
    else:
        parsed = _parse_sse(resp)
        assert parsed["done"] is True
        source_eids = {s["email_id"] for s in parsed["terminal"]["sources"]}
        assert {"apple_receipt", "apple_sub"}.issubset(source_eids)
        assert "apple_old_outside" not in source_eids
        evidence_eids = {ref["email_id"] for ref in parsed["terminal"]["metadata"]["model_visible_evidence"]}
        assert {"apple_receipt", "apple_sub"}.issubset(evidence_eids)

    # Verify generator prompt included display name "Apple <no_reply@email.apple.com>"
    sent_messages = gen.chat.completions.create.call_args.kwargs["messages"]
    assert "Apple <no_reply@email.apple.com>" in sent_messages[-1]["content"]


@pytest.mark.parametrize("endpoint", ["/chat", "/chat/stream"])
def test_general_intent_never_reads_index_or_recent_chunks(real_mailbox_env, monkeypatch, endpoint):
    monkeypatch.setattr(
        db,
        "get_recent_chunks",
        Mock(side_effect=AssertionError("GENERAL must not read index")),
    )
    monkeypatch.setattr(
        pipeline_mod,
        "retrieve",
        Mock(side_effect=AssertionError("GENERAL must not call retrieve")),
    )
    resp = TestClient(api.app).post(endpoint, json={"query": "你好", "session_id": f"gen-{endpoint}"})
    if endpoint == "/chat":
        assert resp.status_code == 200
        assert resp.json()["intent"] == "general"
        assert resp.json()["sources"] == []
    else:
        parsed = _parse_sse(resp)
        assert parsed["done"] is True
        assert parsed["intents"] == ["general"]
        assert parsed["terminal"]["sources"] == []


# ── 5. Regression Tests for Verifier P1/P2 Defects & Live Nested-Table HTML ─


def test_p1_1_older_relevant_brand_email_not_evicted_when_over_10_newer_brand_emails_exist(
    tmp_path, monkeypatch
):
    """P1-1: 12 Dec Apple newsletters + 1 Mar Apple refund must NEVER evict the refund."""
    persist_dir = str(tmp_path / "chroma_p1_1")
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", persist_dir)
    monkeypatch.setattr(cfg, "CHROMA_COLLECTION", "emails")
    monkeypatch.setattr(cfg, "EMBEDDING_MODEL_REVISION", "p11-v1", raising=False)
    monkeypatch.setattr(cfg, "EMBEDDING_DIMENSION", 4, raising=False)
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)
    client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
    monkeypatch.setattr(db, "_get_client", lambda: client)
    monkeypatch.setattr(db, "_collection", None)
    monkeypatch.setattr(db, "_collection_key", None)
    monkeypatch.setattr(db, "resolved_model_revision", lambda: "p11-v1")

    def _refund_vec(text: str) -> list[float]:
        low = text.lower()
        if "退款" in low:
            raw = np.array([10.0, 1.0, 0.1, 0.1], dtype=np.float64)
        else:
            raw = np.array([0.1, 10.0, 0.1, 0.1], dtype=np.float64)
        return (raw / np.linalg.norm(raw)).tolist()

    monkeypatch.setattr(db, "embed_texts", lambda texts: [_refund_vec(t) for t in texts])
    manifests.clear_manifest_cache()
    db.clear_query_embedding_cache()
    retriever.invalidate_bm25_cache()
    try:
        chunks: list[EmailChunk] = []
        for idx in range(12):
            chunks.extend(
                _make_email_chunks(
                    f"apple_news_{idx:02d}",
                    f"Apple 十二月精选推荐 {idx}",
                    [f"App Store 精选应用推荐第 {idx} 期。"],
                    sender="no_reply@email.apple.com",
                    sender_name="Apple",
                    date=f"2026-12-{idx + 1:02d}T10:00:00+00:00",
                )
            )
        chunks.extend(
            _make_email_chunks(
                "apple_refund_mar",
                "Apple 退款确认通知",
                ["您的 App Store 退款申请已通过，退款金额 ¥98.00 将原路退回。"],
                sender="no_reply@email.apple.com",
                sender_name="Apple",
                date="2026-03-15T10:00:00+00:00",
            )
        )
        db.index_chunks(chunks, replace=True)

        # Without reranker: hybrid relevance order is preserved ahead of chronological supplements.
        out_no_rerank = pipeline_mod.retrieve(
            "帮我找一下 App Store 退款的邮件",
            filters={"query": "App Store 退款", "sender": "", "date_hint": "", "labels": []},
            top_n=3,
            reference_time=REF_TIME,
        )
        assert out_no_rerank[0].email_id == "apple_refund_mar"

        # With a perfect reranker: apple_refund_mar stays inside primary and wins #1!
        def perfect_rerank(q, rows, top_n=None, diagnostics=None):
            scored = sorted(rows, key=lambda r: (1 if "退款" in r.content else 0, r.score), reverse=True)
            return scored[:top_n]

        monkeypatch.setattr(pipeline_mod, "rerank", perfect_rerank)
        out_reranked = pipeline_mod.retrieve(
            "帮我找一下 App Store 退款的邮件",
            filters={"query": "App Store 退款", "sender": "", "date_hint": "", "labels": []},
            top_n=3,
            reference_time=REF_TIME,
        )
        assert out_reranked[0].email_id == "apple_refund_mar"
    finally:
        retriever.invalidate_bm25_cache()
        db.clear_query_embedding_cache()
        manifests.clear_manifest_cache()
        client.close()


def test_p1_2_consumer_webmail_domains_never_matched_by_brand_aliases(tmp_path, monkeypatch):
    """P1-2: Personal @163.com, @126.com, @qq.com, @icloud.com, @outlook.com must NOT match brand aliases."""
    for brand, personal_sender in (
        ("网易云音乐", "friend@163.com"),
        ("网易", "friend@163.com"),
        ("网易", "landlord@126.com"),
        ("腾讯", "colleague@qq.com"),
        ("App Store", "friend@icloud.com"),
        ("微软", "friend@outlook.com"),
    ):
        spec = FilterSpec.from_mapping({"sender": brand}, now=REF_TIME)
        assert not spec.matches({"sender": personal_sender, "sender_name": "Friend"}), (brand, personal_sender)

    # Official service domains DO still match!
    assert FilterSpec.from_mapping({"sender": "网易云音乐"}, now=REF_TIME).matches(
        {"sender": "notify@music.163.com", "sender_name": "网易云音乐"}
    )
    assert FilterSpec.from_mapping({"sender": "腾讯"}, now=REF_TIME).matches(
        {"sender": "notice@service.qq.com", "sender_name": "Tencent"}
    )

    # End-to-end: personal @163.com mail must NOT be pulled into Top 3 for "网易云音乐" when 0 NetEase Music emails exist!
    persist_dir = str(tmp_path / "chroma_p1_2")
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", persist_dir)
    monkeypatch.setattr(cfg, "CHROMA_COLLECTION", "emails")
    monkeypatch.setattr(cfg, "EMBEDDING_MODEL_REVISION", "p12-v1", raising=False)
    monkeypatch.setattr(cfg, "EMBEDDING_DIMENSION", 4, raising=False)
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)
    client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
    monkeypatch.setattr(db, "_get_client", lambda: client)
    monkeypatch.setattr(db, "_collection", None)
    monkeypatch.setattr(db, "_collection_key", None)
    monkeypatch.setattr(db, "resolved_model_revision", lambda: "p12-v1")
    monkeypatch.setattr(db, "embed_texts", lambda texts: [_deterministic_vec(t) for t in texts])
    manifests.clear_manifest_cache()
    db.clear_query_embedding_cache()
    retriever.invalidate_bm25_cache()
    try:
        db.index_chunks(
            [
                *_make_email_chunks(
                    "friend_163_1",
                    "周末聚餐安排",
                    ["周六晚上一起吃火锅吧。"],
                    sender="friend1@163.com",
                    sender_name="老王",
                    date="2026-12-03T10:00:00+08:00",
                ),
                *_make_email_chunks(
                    "friend_163_2",
                    "房租转账凭证",
                    ["本月房租已转。"],
                    sender="landlord@163.com",
                    sender_name="房东",
                    date="2026-12-02T10:00:00+08:00",
                ),
            ],
            replace=True,
        )
        out = pipeline_mod.retrieve(
            "最近半个月有收到网易云音乐的邮件吗？",
            filters={"query": "网易云音乐", "sender": "网易云音乐", "date_hint": "最近", "labels": []},
            top_n=3,
            reference_time=REF_TIME,
        )
        assert out == []
    finally:
        retriever.invalidate_bm25_cache()
        db.clear_query_embedding_cache()
        manifests.clear_manifest_cache()
        client.close()


@pytest.mark.parametrize(
    "query,search_query",
    [
        ("最新一封 1099 邮件", "1099"),
        ("latest email about 1099", "1099"),
        ("latest email about 2025", "2025"),
        ("show me the latest email for 401", "401"),
        ("latest 2024 email", "2024"),
        ("recent 1099 email", "1099"),
    ],
)
def test_p1_3_numeric_topic_queries_never_hijacked_into_chronological_mode(query, search_query):
    """P1-3: Form/year numbers like 1099, 2025, 401, 2024 must NOT be stripped by _recency_residual."""
    assert detect_recency_request(query, search_query=search_query, filters={}) is None
    assert detect_recency_request(query, search_query=query, filters={}) is None


def test_p1_3_numeric_topic_1099_retrieves_tax_email_not_unrelated_newest(tmp_path, monkeypatch):
    persist_dir = str(tmp_path / "chroma_p1_3")
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", persist_dir)
    monkeypatch.setattr(cfg, "CHROMA_COLLECTION", "emails")
    monkeypatch.setattr(cfg, "EMBEDDING_MODEL_REVISION", "p13-v1", raising=False)
    monkeypatch.setattr(cfg, "EMBEDDING_DIMENSION", 4, raising=False)
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)
    client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
    monkeypatch.setattr(db, "_get_client", lambda: client)
    monkeypatch.setattr(db, "_collection", None)
    monkeypatch.setattr(db, "_collection_key", None)
    monkeypatch.setattr(db, "resolved_model_revision", lambda: "p13-v1")

    def _tax_vec(text: str) -> list[float]:
        raw = np.array([10.0, 0.1, 0.1, 0.1] if "1099" in text else [0.1, 10.0, 0.1, 0.1], dtype=np.float64)
        return (raw / np.linalg.norm(raw)).tolist()

    monkeypatch.setattr(db, "embed_texts", lambda texts: [_tax_vec(t) for t in texts])
    manifests.clear_manifest_cache()
    db.clear_query_embedding_cache()
    retriever.invalidate_bm25_cache()
    try:
        db.index_chunks(
            [
                *_make_email_chunks(
                    "newest_unrelated",
                    "Daily Digest",
                    ["Unrelated newsletter today."],
                    sender="news@example.test",
                    date="2026-12-04T17:00:00+00:00",
                ),
                *_make_email_chunks(
                    "tax_1099",
                    "Your 1099 Tax Form is Ready",
                    ["Download your Form 1099-NEC tax statement."],
                    sender="payroll@corp.test",
                    date="2026-02-01T10:00:00+00:00",
                ),
            ],
            replace=True,
        )
        diag = {}
        out = pipeline_mod.retrieve(
            "latest email about 1099",
            filters={"query": "1099", "sender": "", "date_hint": "", "labels": []},
            top_n=1,
            reference_time=REF_TIME,
            diagnostics=diag,
        )
        assert [r.email_id for r in out] == ["tax_1099"]
        assert "retrieval_mode" not in diag
    finally:
        retriever.invalidate_bm25_cache()
        db.clear_query_embedding_cache()
        manifests.clear_manifest_cache()
        client.close()


def test_p1_4_windowed_recent_emails_preserve_14d_cutoff_while_superlatives_clear_it(real_mailbox_env):
    """P1-4: Windowed '总结最近的邮件' / 'Summarize my recent emails' keep 14-day cutoff."""
    future_ref = datetime(2027, 6, 1, 12, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    for query, parsed_q, hint in (
        ("总结最近的邮件", "最近的邮件", "最近"),
        ("最近收到的邮件有哪些", "最近收到的邮件", "最近"),
        ("Summarize my recent emails", "recent emails", "recent"),
    ):
        cleaned = sanitize_extracted_filters(
            {"query": parsed_q, "sender": "", "date_hint": hint, "labels": []},
            query,
            now=future_ref,
        )
        assert cleaned["date_hint"] == hint, f"Must preserve 14-day window for {query!r}"
        # With all emails from Dec 2026 and ref=2027-06-01, strict 14-day window returns []!
        assert pipeline_mod.retrieve(query, filters=cleaned, reference_time=future_ref) == []

    # Superlative / counted queries DO clear generic "最近" so older mailboxes still return their newest email(s).
    for query, parsed_q in (
        ("最近一封邮件说的是什么？", "最近一封邮件"),
        ("最新3封邮件", "最新3封邮件"),
        ("最近几封邮件", "最近几封邮件"),
        ("刚收到的邮件内容", "刚收到的邮件"),
        ("latest email", "latest email"),
        ("most recent 3 emails", "most recent 3 emails"),
        ("recent 3 emails", "recent 3 emails"),
    ):
        cleaned = sanitize_extracted_filters(
            {"query": parsed_q, "sender": "", "date_hint": "最近", "labels": []},
            query,
            now=future_ref,
        )
        assert cleaned["date_hint"] == "", f"Superlative query should clear generic recent window: {query!r}"


@pytest.mark.parametrize(
    "generic_role_sender",
    [
        "support",
        "team",
        "billing",
        "noreply",
        "no-reply",
        "notify",
        "service",
        "app",
        "pay",
        "support team",
        "客服",
        "团队",
        "公司",
        "官方",
        "通知",
        "系统",
        "官方客服",
    ],
)
def test_p1_5_generic_role_senders_remain_strictly_fail_closed(tmp_path, monkeypatch, generic_role_sender):
    """P1-5: Generic single-word role/local-part tokens must NOT trigger zero-hit fallback."""
    assert is_brand_or_service_sender(generic_role_sender) is False

    # Verify concrete repro: sender="support" must NOT leak Alice's email saying "great support"!
    if generic_role_sender == "support":
        persist_dir = str(tmp_path / "chroma_p1_5")
        monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", persist_dir)
        monkeypatch.setattr(cfg, "CHROMA_COLLECTION", "emails")
        monkeypatch.setattr(cfg, "EMBEDDING_MODEL_REVISION", "p15-v1", raising=False)
        monkeypatch.setattr(cfg, "EMBEDDING_DIMENSION", 4, raising=False)
        monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)
        client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
        monkeypatch.setattr(db, "_get_client", lambda: client)
        monkeypatch.setattr(db, "_collection", None)
        monkeypatch.setattr(db, "_collection_key", None)
        monkeypatch.setattr(db, "resolved_model_revision", lambda: "p15-v1")
        monkeypatch.setattr(db, "embed_texts", lambda texts: [_deterministic_vec(t) for t in texts])
        manifests.clear_manifest_cache()
        db.clear_query_embedding_cache()
        retriever.invalidate_bm25_cache()
        try:
            db.index_chunks(
                _make_email_chunks(
                    "body_support",
                    "Project Wrap-up",
                    ["Thank you for your great support on this project."],
                    sender="alice@corp.test",
                    sender_name="Alice",
                    date="2026-12-03T10:00:00+00:00",
                ),
                replace=True,
            )
            diag = {}
            out = pipeline_mod.retrieve(
                "找一下 support 发来的邮件",
                filters={"query": "project", "sender": "support", "date_hint": "", "labels": []},
                reference_time=REF_TIME,
                diagnostics=diag,
            )
            assert out == []
            assert "sender_fallback" not in diag
        finally:
            retriever.invalidate_bm25_cache()
            db.clear_query_embedding_cache()
            manifests.clear_manifest_cache()
            client.close()


def test_p2_iso_date_metadata_questions_and_brand_recency_inquiry(real_mailbox_env):
    """P2-1, P2-2, P2-3 edge cases."""
    # P2-1: "今天最新一封邮件" with planner-normalized ISO date_hint="2026-12-05"
    iso_today = pipeline_mod.retrieve(
        "今天最新一封邮件",
        filters={"query": "最新一封邮件", "sender": "", "date_hint": "2026-12-05", "labels": []},
        reference_time=REF_TIME,
    )
    assert [r.email_id for r in iso_today] == ["cocoduck_latest", "cocoduck_latest"]

    # P2-2: Metadata questions on the single newest email + "刚收到的信"
    for meta_query in (
        "最近一封邮件是谁发的？",
        "最新一封邮件什么时候发的",
        "who sent the latest email?",
        "刚收到的信",
    ):
        rec = detect_recency_request(meta_query, filters={})
        assert rec is not None and rec.count == 1, (meta_query, rec)
        res = pipeline_mod.retrieve(meta_query, filters={}, top_n=1, reference_time=REF_TIME)
        assert [r.email_id for r in res] == ["cocoduck_latest"]

    # P2-3: "App Store 最近一封邮件说的是什么？" with sender=""
    assert is_brand_mail_inquiry("App Store 最近一封邮件说的是什么？", "app store") is True
    brand_latest = pipeline_mod.retrieve(
        "App Store 最近一封邮件说的是什么？",
        filters={"query": "App Store 最近一封邮件", "sender": "", "date_hint": "", "labels": []},
        top_n=2,
        reference_time=REF_TIME,
    )
    assert {r.email_id for r in brand_latest}.issubset({"apple_receipt", "apple_sub", "apple_old_outside"})
    assert "openai_bait" not in {r.email_id for r in brand_latest}


def test_finding_6_chronological_skips_nested_table_boilerplate_and_selects_substantive_body(
    tmp_path, monkeypatch
):
    """Live Finding #6: 28-chunk HTML email with subject-only + \\n\\n + [nested table] boilerplate
    chunks before readable body chunks at indices 13 and 25 must return chunks 13 & 25 (sidecar + legacy)."""
    persist_dir = str(tmp_path / "chroma_nested_tbl")
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", persist_dir)
    monkeypatch.setattr(cfg, "CHROMA_COLLECTION", "emails")
    monkeypatch.setattr(cfg, "EMBEDDING_MODEL_REVISION", "ntbl-v1", raising=False)
    monkeypatch.setattr(cfg, "EMBEDDING_DIMENSION", 4, raising=False)
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)
    client = chromadb.PersistentClient(path=persist_dir, settings=Settings(anonymized_telemetry=False))
    monkeypatch.setattr(db, "_get_client", lambda: client)
    monkeypatch.setattr(db, "_collection", None)
    monkeypatch.setattr(db, "_collection_key", None)
    monkeypatch.setattr(db, "resolved_model_revision", lambda: "ntbl-v1")
    monkeypatch.setattr(db, "embed_texts", lambda texts: [_deterministic_vec(t) for t in texts])
    manifests.clear_manifest_cache()
    db.clear_query_embedding_cache()
    retriever.invalidate_bm25_cache()
    try:
        raw_parts: list[str] = []
        for idx in range(28):
            if idx == 0:
                raw_parts.append("Subject: 新设备登录提醒\n\n")
            elif idx % 2 == 0:
                raw_parts.append("\n\n")
            elif idx == 13:
                raw_parts.append(
                    '[Table pe7a84a5fb23at1 row pe7a84a5fb23at1:r13 status=nested_table_flattened] '
                    'pe7a84a5fb23at1:r13:c1 "column 1"="[nested table] 系统检测到您的账号于 2026-12-05 01:29 在新设备登录"'
                )
            elif idx == 25:
                raw_parts.append(
                    '[Table pe7a84a5fb23at1 row pe7a84a5fb23at1:r25 status=nested_table_flattened] '
                    'pe7a84a5fb23at1:r25:c1 "column 1"="[nested table] 登录网易邮箱网页版查看安全记录并修改密码"'
                )
            else:
                raw_parts.append(
                    f'[Table pe7a84a5fb23at1 row pe7a84a5fb23at1:r{idx} status=nested_table_flattened] '
                    f'pe7a84a5fb23at1:r{idx}:c1 "column 1"="[nested table]"'
                )
        full_text = "".join(raw_parts)
        source_sha = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
        chunks: list[EmailChunk] = []
        cursor = 0
        for idx, part in enumerate(raw_parts):
            start, end = cursor, cursor + len(part)
            cursor = end
            chunks.append(
                EmailChunk(
                    chunk_id=f"login_alert_chunk_{idx}",
                    email_id="login_alert",
                    chunk_index=idx,
                    content=part,
                    metadata={
                        "subject": "新设备登录提醒",
                        "sender": "notice@service.netease.com",
                        "sender_name": "网易安全中心",
                        "date": "2026-12-04T17:29:17+00:00",
                        "labels": '["INBOX"]',
                        "label_names": "[]",
                        "thread_id": "thread-login",
                        "message_id": "msg-login",
                        "in_reply_to": "",
                        "source_start": start,
                        "source_end": end,
                        "source_length": len(full_text),
                        "source_sha256": source_sha,
                    },
                )
            )
        # Also include an email that genuinely has ONLY boilerplate chunks to test graceful fallback.
        only_empty_table = '[Table empty1 row empty1:r1 status=nested_table_flattened] empty1:r1:c1 "column 1"="[nested table]"'
        chunks.append(
            EmailChunk(
                chunk_id="empty_tbl_chunk_0",
                email_id="empty_tbl_mail",
                chunk_index=0,
                content=only_empty_table,
                metadata={
                    "subject": "纯嵌套表占位邮件",
                    "sender": "empty@service.test",
                    "sender_name": "",
                    "date": "2026-12-01T10:00:00+00:00",
                    "labels": '["INBOX"]',
                    "label_names": "[]",
                    "thread_id": "thread-empty",
                    "message_id": "msg-empty",
                    "in_reply_to": "",
                    "source_start": 0,
                    "source_end": len(only_empty_table),
                    "source_length": len(only_empty_table),
                    "source_sha256": hashlib.sha256(only_empty_table.encode("utf-8")).hexdigest(),
                },
            )
        )
        db.index_chunks(chunks, replace=True)

        # Sidecar path: "最近一封邮件说的是什么？" (top_n=3) returns exact substantive chunks 13 & 25!
        out_sidecar = pipeline_mod.retrieve(
            "最近一封邮件说的是什么？",
            filters={"query": "最近一封邮件", "sender": "", "date_hint": "", "labels": []},
            reference_time=REF_TIME,
        )
        assert [r.chunk_id for r in out_sidecar] == ["login_alert_chunk_13", "login_alert_chunk_25"]
        assert "系统检测到" in out_sidecar[0].content
        assert "登录网易邮箱网页版" in out_sidecar[1].content

        # top_n=1 returns chunk 13 (NOT chunk 0/1/3)!
        out_one = pipeline_mod.retrieve(
            "最近一封邮件说的是什么？",
            filters={},
            top_n=1,
            reference_time=REF_TIME,
        )
        assert [r.chunk_id for r in out_one] == ["login_alert_chunk_13"]

        # Multi-email recency ("最新2封邮件") picks chunk 13 for login_alert and falls back gracefully to chunk 0 for empty_tbl_mail!
        out_two = pipeline_mod.retrieve("最新2封邮件", filters={}, reference_time=REF_TIME)
        assert [r.chunk_id for r in out_two] == ["login_alert_chunk_13", "empty_tbl_chunk_0"]

        # Legacy fallback path (no sidecar): 100% identical parity!
        monkeypatch.setattr(db, "_ensure_sidecar", lambda *a, **kw: None)
        out_legacy = pipeline_mod.retrieve(
            "最近一封邮件说的是什么？",
            filters={},
            reference_time=REF_TIME,
        )
        assert [r.chunk_id for r in out_legacy] == ["login_alert_chunk_13", "login_alert_chunk_25"]
    finally:
        retriever.invalidate_bm25_cache()
        db.clear_query_embedding_cache()
        manifests.clear_manifest_cache()
        client.close()


@pytest.mark.parametrize(
    "query,search_query,expected_count",
    [
        ("最近一封邮件是什么时候", "最近一封邮件 时间", 1),
        ("最近一封邮件是什么时候？", "最近一封邮件 发件时间", 1),
        ("最近一封邮件是什么时候发的", "最近一封邮件 收到时间", 1),
        ("最近一封邮件是什么时候收到的", "最近一封邮件", 1),
        ("最近一封邮件是什么时间", "最近一封邮件 时间", 1),
        ("最近一封邮件是哪天", "最近一封邮件 日期", 1),
        ("最近一封邮件是哪一天收到的", "最近一封邮件", 1),
        ("最近一封邮件是几月几号发的", "最近一封邮件 日期", 1),
        ("最近一封邮件的时间", "最近一封邮件 时间", 1),
        ("最近的一封邮件是什么时候", "最近一封邮件", 1),
        ("最近一封邮件发了什么", "最近一封邮件 正文", 1),
        ("最近一封邮件发件人是谁", "最近一封邮件 发件人", 1),
        ("最新邮件是什么时候", "最新邮件 时间", None),
        ("when did the latest email arrive?", "latest email time", 1),
        ("what time was the latest email sent?", "latest email timestamp", 1),
    ],
)
def test_recency_time_and_metadata_phrasings_avoid_prefix_collision(query, search_query, expected_count):
    """Regression: '是什么时候' / '是什么时间' / '是哪天' / '发了什么' must not collide with '是什么'."""
    req = detect_recency_request(query, search_query=search_query, filters={"query": search_query})
    assert req is not None, f"Expected recency detection for {query!r} (search_query={search_query!r})"
    assert req.count == expected_count
    assert req.is_superlative is True


@pytest.mark.parametrize(
    "topical_query,search_query",
    [
        ("最近关于面试时间的邮件", "面试时间"),
        ("最近一封关于发票的邮件是什么时候", "发票 时间"),
        ("最新一封 1099 邮件是什么时候", "1099 时间"),
        ("最近一封里提到的会议是什么时候", "会议 时间"),
        ("latest email about meeting time", "meeting time"),
    ],
)
def test_recency_time_metadata_additions_keep_topical_queries_safe(topical_query, search_query):
    assert detect_recency_request(topical_query, search_query=search_query, filters={}) is None


def test_recency_when_query_end_to_end_returns_newest_email(real_mailbox_env):
    """Regression: '最近一封邮件是什么时候' hits the newest email via chronological shortcut."""
    diag = {}
    cleaned = sanitize_extracted_filters(
        {"query": "最近一封邮件 时间", "sender": "", "date_hint": "最近", "labels": []},
        "最近一封邮件是什么时候",
        now=REF_TIME,
    )
    assert cleaned["date_hint"] == ""
    out = pipeline_mod.retrieve(
        "最近一封邮件是什么时候",
        filters=cleaned,
        top_n=3,
        reference_time=REF_TIME,
        diagnostics=diag,
    )
    assert diag.get("retrieval_mode") == "chronological"
    assert out and out[0].email_id == "cocoduck_latest"


# ── 6. Prompt Contracts & Python 3.10 AST Compliance ─────────────────────────


def test_prompts_document_brand_and_recency_rules_and_parse_python_310():
    assert "App Store" in coord_mod._PLANNER_SYSTEM
    assert "reason" not in coord_mod._PLANNER_SYSTEM
    assert "App Store" in pipeline_mod._FILTER_SYSTEM
    assert pipeline_mod._FUSED_REWRITE_FILTER_SYSTEM.startswith(pipeline_mod._FILTER_SYSTEM)

    for rel_path in (
        "core/filters.py",
        "core/embedder.py",
        "core/retriever.py",
        "core/pipeline.py",
        "core/generator.py",
        "agents/coordinator.py",
        "tests/test_recency_and_brand_retrieval.py",
    ):
        source = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path, feature_version=(3, 10))
        assert isinstance(tree, ast.Module)
