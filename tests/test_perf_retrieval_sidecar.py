"""Phase 1 retrieval, SQLite sidecar, FTS5 unigram-OR, manifest & delta tests."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

import numpy as np
import pytest

chromadb = pytest.importorskip("chromadb")
from chromadb.config import Settings

import config.settings as cfg
from agents.runtime import RunContext, current_run, use_run_context
from core import (
    embedder as db,
    evidence_pages,
    index_delta,
    index_generation,
    index_manifest as manifests,
    retriever,
)
from core.evidence import with_visible_reference
from core.evidence_pages import (
    EvidenceCursorError,
    EvidenceVersionMismatch,
    SearchPages,
    clear_scoped_stats_cache,
    compute_scoped_stats,
    read_thread_evidence,
)
from core.filters import FilterCoverageError, FilterSpec
from core.index_metrics import collect_index_metrics
from models.schemas import EmailChunk


def _make_chunk(
    email_id: str,
    index: int = 0,
    content: str = "预算 审批 会议纪要 OKR v2",
    *,
    chunk_id: str | None = None,
    sender: str = "Alice <alice@example.com>",
    sender_name: str = "",
    date: str = "2026-09-10T10:00:00",
    labels: str = '["INBOX","WORK"]',
    label_names: str = "[]",
    thread_id: str = "thread-1",
    message_id: str = "",
    in_reply_to: str = "",
    **extra,
) -> EmailChunk:
    cid = chunk_id or f"{email_id}_chunk_{index}"
    meta = {
        "source_start": 0,
        "source_end": len(content),
        "source_length": len(content),
        "source_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "sender": sender,
        "sender_name": sender_name,
        "date": date,
        "labels": labels,
        "label_names": label_names,
        "thread_id": thread_id,
        "message_id": message_id or f"msg-{email_id}",
        "in_reply_to": in_reply_to,
        **extra,
    }
    return EmailChunk(
        chunk_id=cid,
        email_id=email_id,
        chunk_index=index,
        content=content,
        metadata=meta,
    )


def _deterministic_vec(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = np.array([digest[i] + 1.0 for i in range(4)], dtype=np.float64)
    raw = raw / np.linalg.norm(raw)
    return raw.tolist()


@pytest.fixture
def chroma_env(tmp_path, monkeypatch):
    persist_dir = str(tmp_path / "chroma")
    monkeypatch.setattr(cfg, "CHROMA_PERSIST_DIR", persist_dir)
    monkeypatch.setattr(cfg, "CHROMA_COLLECTION", "emails")
    monkeypatch.setattr(cfg, "EMBEDDING_MODEL_REVISION", "perf-test-v1", raising=False)
    monkeypatch.setattr(cfg, "EMBEDDING_DIMENSION", 4, raising=False)
    client = chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    monkeypatch.setattr(db, "_get_client", lambda: client)
    monkeypatch.setattr(db, "_collection", None)
    monkeypatch.setattr(db, "_collection_key", None)
    monkeypatch.setattr(db, "resolved_model_revision", lambda: "perf-test-v1")
    monkeypatch.setattr(db, "embed_texts", lambda texts: [_deterministic_vec(t) for t in texts])
    manifests.clear_manifest_cache()
    db.clear_query_embedding_cache()
    retriever.invalidate_bm25_cache()
    try:
        yield client
    finally:
        retriever.invalidate_bm25_cache()
        db.clear_query_embedding_cache()
        manifests.clear_manifest_cache()
        client.close()


# ── 1. Timezone-safe sidecar & DST fail-closed parity ────────────────────────


def test_sidecar_stores_naive_dates_without_utc_flattening_and_matches_filterspec(chroma_env):
    chunks = [
        _make_chunk("naive_morning", date="2026-09-10T01:30:00", sender="alice@example.com", labels='["WORK","URGENT"]'),
        _make_chunk("naive_date_only", date="2026-09-10", sender="alice@example.com", labels='["WORK"]'),
        _make_chunk("utc_early", date="2026-09-10T01:30:00Z", sender="alice@example.com", labels='["WORK","URGENT"]'),
        _make_chunk("offset_ny", date="2026-09-09T23:30:00-04:00", sender="bob@example.com", labels='["WORK"]'),
        _make_chunk("invalid_date", date="not-a-date", sender="alice@example.com", labels='["WORK"]'),
        _make_chunk("empty_date", date="", sender="alice@example.com", labels='["WORK"]'),
    ]
    db.index_chunks(chunks, replace=True)
    gen = manifests.read_active_manifest()["generation"]
    sidecar = manifests.sidecar_path(gen)
    assert sidecar.exists()

    # Verify sidecar schema: naive dates MUST NOT have static UTC epoch values.
    with sqlite3.connect(sidecar.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
        rows = {
            r[0]: r[1:]
            for r in conn.execute(
                "SELECT email_id, date_valid, date_has_tz, date_utc_ms, date_naive_iso FROM chunks"
            ).fetchall()
        }
    assert rows["naive_morning"] == (1, 0, None, "2026-09-10T01:30:00.000000")
    assert rows["naive_date_only"] == (1, 0, None, "2026-09-10T00:00:00.000000")
    assert rows["utc_early"][0] == 1 and rows["utc_early"][1] == 1 and rows["utc_early"][2] is not None and rows["utc_early"][3] is None
    assert rows["invalid_date"] == (0, 0, None, None)

    all_meta = [c.metadata | {"email_id": c.email_id, "chunk_index": c.chunk_index} for c in chunks]
    # Compare sidecar matching against brute-force FilterSpec.matches across multiple timezones!
    for tz in (timezone.utc, timezone(timedelta(hours=8)), ZoneInfo("America/New_York")):
        now = datetime(2026, 9, 15, 12, 0, tzinfo=tz)
        for mapping in (
            {"date_hint": "2026-09-10"},
            {"date_hint": "2026-09-09"},
            {"sender": "ALICE", "date_hint": "2026-09-10"},
            {"sender": "alice", "labels": ["work", "urgent"], "date_hint": "2026-09-10"},
            {"labels": ["WORK"], "date_hint": "2026-09-09 to 2026-09-10"},
        ):
            scope = FilterSpec.from_mapping(mapping, now=now)
            expected = {m["email_id"] for m in all_meta if scope.matches(m)}
            vec_ids = {r["email_id"] for r in db.search_similar("预算", top_k=20, filters=scope)}
            lex_ids = {r.email_id for r in retriever.bm25_search("预算", top_k=20, filters=scope)}
            flt_ids = {r["metadata"]["email_id"] for r in db.get_filtered_chunks(scope)}
            assert vec_ids == expected, (tz, mapping, vec_ids, expected)
            assert lex_ids == expected, (tz, mapping, lex_ids, expected)
            assert flt_ids == expected, (tz, mapping, flt_ids, expected)


@pytest.mark.parametrize(
    "bad_naive_date",
    [
        "2026-11-01T01:30:00",  # fall-back ambiguous in America/New_York
        "2026-03-08T02:30:00",  # spring-forward nonexistent in America/New_York
    ],
)
def test_dst_ambiguous_and_nonexistent_naive_dates_fail_closed_identically(chroma_env, bad_naive_date):
    chunks = [
        _make_chunk("ambig_alice", sender="alice@example.com", date=bad_naive_date, labels='["WORK"]'),
        _make_chunk("normal_alice", sender="alice@example.com", date="2026-09-10T10:00:00", labels='["WORK"]'),
        _make_chunk("normal_bob", sender="bob@example.com", date="2026-09-10T10:00:00", labels='["WORK"]'),
    ]
    db.index_chunks(chunks, replace=True)
    ny = ZoneInfo("America/New_York")
    # Even querying a DIFFERENT day (2026-09-10) must raise FilterCoverageError when
    # ambig_alice passes sender+labels (matching FilterSpec.matches short-circuit semantics).
    alice_scope = FilterSpec.from_mapping(
        {"sender": "alice", "date_hint": "2026-09-10"},
        now=datetime(2026, 9, 10, 12, tzinfo=ny),
    )
    for invoke in (
        lambda: db.search_similar("预算", top_k=5, filters=alice_scope),
        lambda: retriever.bm25_search("预算", top_k=5, filters=alice_scope),
        lambda: db.get_filtered_chunks(alice_scope),
        lambda: compute_scoped_stats(
            db.get_all_metadata(),
            filters={"sender": "alice", "date_hint": "2026-09-10"},
            now=datetime(2026, 9, 10, 12, tzinfo=ny),
        ),
    ):
        with pytest.raises(FilterCoverageError):
            invoke()

    # Sender filter excludes ambig_alice BEFORE date evaluation -> must succeed!
    bob_scope = FilterSpec.from_mapping(
        {"sender": "bob", "date_hint": "2026-09-10"},
        now=datetime(2026, 9, 10, 12, tzinfo=ny),
    )
    assert [r["email_id"] for r in db.search_similar("预算", top_k=5, filters=bob_scope)] == ["normal_bob"]
    assert [r.email_id for r in retriever.bm25_search("预算", top_k=5, filters=bob_scope)] == ["normal_bob"]


def test_dst_transition_day_unambiguous_boundaries_match_filterspec(chroma_env):
    ny = ZoneInfo("America/New_York")
    chunks = [
        _make_chunk("before_fb", date="2026-11-01T00:30:00"),
        _make_chunk("after_fb", date="2026-11-01T02:30:00"),
        _make_chunk("aware_fb_edt", date="2026-11-01T01:30:00-04:00"),
        _make_chunk("aware_fb_est", date="2026-11-01T01:30:00-05:00"),
        _make_chunk("next_day", date="2026-11-02T00:00:00"),
    ]
    db.index_chunks(chunks, replace=True)
    scope = FilterSpec.from_mapping(
        {"date_hint": "2026-11-01"},
        now=datetime(2026, 11, 5, 12, tzinfo=ny),
    )
    all_meta = [c.metadata | {"email_id": c.email_id, "chunk_index": c.chunk_index} for c in chunks]
    expected = {m["email_id"] for m in all_meta if scope.matches(m)}
    assert expected == {"before_fb", "after_fb", "aware_fb_edt", "aware_fb_est"}
    assert {r["email_id"] for r in db.search_similar("预算", top_k=10, filters=scope)} == expected
    assert {r.email_id for r in retriever.bm25_search("预算", top_k=10, filters=scope)} == expected


def test_sidecar_auto_lazy_builds_atomically_when_missing(chroma_env):
    db.index_chunks(
        [
            _make_chunk("e1", content="预算 方案 A", sender="alice@example.com"),
            _make_chunk("e2", content="报销 方案 B", sender="bob@example.com"),
        ],
        replace=True,
    )
    gen = manifests.read_active_manifest()["generation"]
    sidecar = manifests.sidecar_path(gen)
    assert sidecar.exists()
    sidecar.unlink()
    db.invalidate_sidecar_caches()
    assert not sidecar.exists()

    scope = FilterSpec.from_mapping({"sender": "alice"}, now=datetime(2026, 9, 10, tzinfo=timezone.utc))
    hits = db.search_similar("预算", top_k=5, filters=scope)
    assert [h["email_id"] for h in hits] == ["e1"]
    assert sidecar.exists()
    assert not list(sidecar.parent.glob("*.tmp"))


# ── 2. Chroma ids= filtered vector search exact parity ───────────────────────


def test_chroma_ids_filtered_search_exact_parity_and_chunking(chroma_env, monkeypatch):
    chunks = [
        _make_chunk(
            f"e{i:02d}",
            content=f"项目进度报告 编号{i} 关键里程碑",
            sender="alice@example.com" if i % 2 == 0 else "bob@example.com",
            labels='["WORK","Q3"]' if i % 3 == 0 else '["WORK"]',
            date=f"2026-09-{(i % 20) + 1:02d}T09:00:00",
        )
        for i in range(40)
    ]
    db.index_chunks(chunks, replace=True)
    collection = db._get_collection()
    scope = FilterSpec.from_mapping(
        {"sender": "alice", "labels": ["work"], "date_hint": "2026-09-01 to 2026-09-15"},
        now=datetime(2026, 9, 20, tzinfo=timezone.utc),
    )

    # Verify Chroma is queried with ids= (and NOT where="$or"), including multi-batch chunking.
    monkeypatch.setattr(cfg, "FILTER_VECTOR_ID_BATCH_SIZE", 5, raising=False)
    with patch.object(collection, "query", wraps=collection.query) as spy_query:
        results = db.search_similar("项目进度报告 编号10", top_k=5, filters=scope)
    assert spy_query.call_count >= 2
    assert all("ids" in call.kwargs and "where" not in call.kwargs for call in spy_query.call_args_list)

    # Compare against exact brute-force cosine similarity over matching chunks.
    qvec = np.asarray(_deterministic_vec("项目进度报告 编号10"), dtype=np.float64)
    expected_ranked = []
    for c in chunks:
        if scope.matches(c.metadata):
            v = np.asarray(_deterministic_vec(c.content), dtype=np.float64)
            score = float(np.dot(qvec, v))
            expected_ranked.append((score, c.chunk_id))
    expected_ranked.sort(key=lambda item: (-item[0], item[1]))
    assert [r["chunk_id"] for r in results] == [cid for _, cid in expected_ranked[:5]]

    # Empty match must return [] WITHOUT invoking embed_texts.
    empty_scope = FilterSpec.from_mapping({"sender": "nobody"}, now=datetime(2026, 9, 20, tzinfo=timezone.utc))
    encode_spy = Mock(side_effect=AssertionError("embed_texts must not run on empty filter match"))
    monkeypatch.setattr(db, "embed_texts", encode_spy)
    assert db.search_similar("anything", top_k=5, filters=empty_scope) == []
    encode_spy.assert_not_called()


# ── 3. Local-first model loading & query embedding LRU cache ─────────────────


def test_get_model_tries_local_files_only_first_then_falls_back(monkeypatch):
    calls = []

    class FakeST:
        def __init__(self, model_name_or_path, *, device=None, revision=None, local_files_only=False):
            calls.append((model_name_or_path, device, revision, local_files_only))
            if local_files_only and len(calls) == 2:
                raise OSError("local cache miss")

    monkeypatch.setattr(db, "_model", None)
    monkeypatch.setattr(db, "_model_key", None)
    monkeypatch.setattr(cfg, "EMBEDDING_MODEL", "fake/model-a")
    monkeypatch.setattr(cfg, "EMBEDDING_DEVICE", "cpu")
    monkeypatch.setattr(cfg, "EMBEDDING_MODEL_REVISION", "rev-1", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeST))

    # First load succeeds locally with local_files_only=True.
    m1 = db._get_model()
    assert isinstance(m1, FakeST)
    assert calls == [("fake/model-a", "cpu", "rev-1", True)]

    # Switch model -> local miss raises OSError -> retries online with local_files_only=False.
    monkeypatch.setattr(cfg, "EMBEDDING_MODEL", "fake/model-b")
    m2 = db._get_model()
    assert isinstance(m2, FakeST)
    assert calls[1:] == [
        ("fake/model-b", "cpu", "rev-1", True),
        ("fake/model-b", "cpu", "rev-1", False),
    ]


def test_query_embedding_lru_cache_and_compatibility_guards(chroma_env, monkeypatch):
    db.index_chunks([_make_chunk("e1", content="预算 审批 报告")], replace=True)
    encode = Mock(side_effect=lambda texts: [_deterministic_vec(t) for t in texts])
    monkeypatch.setattr(db, "embed_texts", encode)
    monkeypatch.setattr(db, "_model", None)  # Never loaded!
    monkeypatch.setattr(cfg, "QUERY_EMBEDDING_CACHE_SIZE", 2, raising=False)
    db.clear_query_embedding_cache()

    # Repeat identical query hits cache without calling embed_texts again.
    r1 = db.search_similar("预算 审批", top_k=1)
    r2 = db.search_similar("预算 审批", top_k=1)
    assert r1[0]["chunk_id"] == r2[0]["chunk_id"] == "e1_chunk_0"
    assert encode.call_count == 1

    # LRU eviction with maxsize=2.
    db.search_similar("query-2", top_k=1)
    db.search_similar("query-3", top_k=1)
    assert encode.call_count == 3
    db.search_similar("预算 审批", top_k=1)  # evicted -> re-encodes
    assert encode.call_count == 4

    # Compatibility checks MUST still fire on revision mismatch or unknown revision!
    monkeypatch.setattr(db, "resolved_model_revision", lambda: "wrong-rev")
    with pytest.raises(manifests.IndexCompatibilityError, match="revision"):
        db.search_similar("query-3", top_k=1)

    monkeypatch.setattr(db, "resolved_model_revision", lambda: None)
    with pytest.raises(manifests.IndexCompatibilityError, match="revision"):
        db.search_similar("query-3", top_k=1)


# ── 4. Persistent Unigram OR FTS5 & Parallel hybrid_search ───────────────────


def test_persistent_fts5_unigram_or_filtered_and_unfiltered(chroma_env):
    chunks = [
        _make_chunk("e1", content="Q3 预算审批 完整方案 OKR", sender="alice@example.com", labels='["FINANCE"]'),
        _make_chunk("e2", content="预备会议 通知", sender="alice@example.com", labels='["GENERAL"]'),
        _make_chunk("e3", content="预算审批 财务复核", sender="bob@example.com", labels='["FINANCE"]'),
    ]
    db.index_chunks(chunks, replace=True)
    collection = db._get_collection()

    # FTS5 sidecar search must NOT call collection.get!
    with patch.object(collection, "get", side_effect=AssertionError("FTS5 must not scan Chroma")):
        # Unigram OR: "预算 审批" matches e1 (all 4 CJK unigrams), e3 (all 4), AND e2 (only '预'!)
        hits = retriever.bm25_search("预算 审批", top_k=5)
        assert {h.email_id for h in hits} == {"e1", "e2", "e3"}
        # Full match e1/e3 must outrank partial 1-char match e2.
        assert hits[-1].email_id == "e2"
        assert all(h.score > 0 for h in hits)

        # Filtered FTS5: sender=alice + label=finance -> only e1!
        scope = FilterSpec.from_mapping(
            {"sender": "alice", "labels": ["finance"]},
            now=datetime(2026, 9, 10, tzinfo=timezone.utc),
        )
        filtered = retriever.bm25_search("预算 审批", top_k=5, filters=scope)
        assert [h.email_id for h in filtered] == ["e1"]

        # FTS5 keywords / punctuation / empty / 300-token balanced OR query must all work safely.
        assert retriever.bm25_search("NOT OR AND NEAR", top_k=5) == []
        assert retriever.bm25_search("!!! --- ???", top_k=5) == []
        big_query = " ".join(f"tok{i}" for i in range(300)) + " OKR"
        big_hits = retriever.bm25_search(big_query, top_k=5)
        assert [h.email_id for h in big_hits] == ["e1"]


def test_hybrid_search_runs_branches_in_parallel_with_contextvars(chroma_env, monkeypatch):
    barrier = threading.Barrier(2, timeout=3.0)
    seen = {}

    def fake_vec(query, top_k=None, **kwargs):
        seen["vec_run"] = current_run()
        seen["vec_manifest"] = db.current_index_manifest()
        barrier.wait()
        return []

    def fake_bm25(query, top_k=None, **kwargs):
        seen["bm25_run"] = current_run()
        seen["bm25_manifest"] = db.current_index_manifest()
        barrier.wait()
        return []

    db.index_chunks([_make_chunk("e1")], replace=True)
    monkeypatch.setattr(cfg, "ENABLE_BM25", True)
    monkeypatch.setattr(retriever, "vector_search", fake_vec)
    monkeypatch.setattr(retriever, "bm25_search", fake_bm25)

    run = RunContext(owner_id="alice", session_id="s-par")
    with use_run_context(run), db.index_snapshot():
        expected_gen = db.current_index_manifest()["generation"]
        assert retriever.hybrid_search("parallel", top_k=3) == []

    # Barrier would have timed out if calls were sequential!
    assert seen["vec_run"] is run and seen["bm25_run"] is run
    assert seen["vec_manifest"]["generation"] == expected_gen
    assert seen["bm25_manifest"]["generation"] == expected_gen


# ── 5. get_email_chunk fast path ─────────────────────────────────────────────


def test_get_email_chunk_fast_path_standard_and_custom_ids(chroma_env):
    db.index_chunks(
        [
            _make_chunk("std", index=0, content="first chunk"),
            _make_chunk("std", index=1, content="second chunk"),
            _make_chunk("custom", index=1, chunk_id="weird-custom-cid", content="custom id chunk"),
        ],
        replace=True,
    )
    collection = db._get_collection()
    with patch.object(collection, "get", wraps=collection.get) as spy_get:
        row_std = db.get_email_chunk("std", 1)
        row_custom = db.get_email_chunk("custom", 1)
        row_missing = db.get_email_chunk("std", 99)
    assert row_std["chunk_id"] == "std_chunk_1" and row_std["content"] == "second chunk"
    assert row_custom["chunk_id"] == "weird-custom-cid" and row_custom["content"] == "custom id chunk"
    assert row_missing is None
    # Standard ID hits in 1 direct ids=[...] call; custom ID resolves via sidecar -> direct ids=[...];
    # missing ID never falls back to a Chroma where scan!
    assert len(spy_get.call_args_list) == 4
    assert spy_get.call_args_list[0].kwargs["ids"] == ["std_chunk_1"]
    assert all("ids" in call.kwargs and "where" not in call.kwargs for call in spy_get.call_args_list)


def test_get_email_chunk_no_sidecar_ids_fast_path_and_where_fallback(monkeypatch):
    class DirectOrWhereCollection:
        def __init__(self):
            self.calls = []
            self.rows = {
                "m1_chunk_0": ("body-0", {"email_id": "m1", "chunk_index": 0}),
                "legacy-id": ("body-1", {"email_id": "m2", "chunk_index": 1}),
            }

        def get(self, ids=None, where=None, include=None, limit=None):
            self.calls.append({"ids": ids, "where": where})
            if ids is not None:
                found = [cid for cid in ids if cid in self.rows]
            else:
                clauses = where["$and"]
                eid = clauses[0]["email_id"]
                cidx = clauses[1]["chunk_index"]
                found = [
                    cid for cid, (_, m) in self.rows.items()
                    if m["email_id"] == eid and m["chunk_index"] == cidx
                ]
            return {
                "ids": found,
                "documents": [self.rows[cid][0] for cid in found],
                "metadatas": [self.rows[cid][1] for cid in found],
            }

    col = DirectOrWhereCollection()
    monkeypatch.setattr(db, "_descriptor", lambda: (("k", "c"), None))
    monkeypatch.setattr(db, "_get_collection", lambda: col)

    assert db.get_email_chunk("m1", 0)["chunk_id"] == "m1_chunk_0"
    assert col.calls[-1] == {"ids": ["m1_chunk_0"], "where": None}

    assert db.get_email_chunk("m2", 1)["chunk_id"] == "legacy-id"
    assert col.calls[-2] == {"ids": ["m2_chunk_1"], "where": None}
    assert col.calls[-1]["where"] is not None


# ── 6. Fast read_thread_evidence & compute_scoped_stats ──────────────────────


def test_thread_and_scoped_stats_sidecar_parity_and_caching(chroma_env):
    ny = ZoneInfo("America/New_York")
    chunks = [
        _make_chunk("e1", index=0, thread_id="t-alpha", message_id="m1", date="2026-09-10T00:30:00Z", sender="alice@example.com", labels='["WORK"]'),
        _make_chunk("e1", index=1, thread_id="t-alpha", message_id="m1", date="2026-09-10T00:30:00Z", sender="alice@example.com", labels='["WORK"]'),
        _make_chunk("e2", index=0, thread_id="t-alpha", message_id="m2", in_reply_to="m1", date="2026-09-10T05:00:00Z", sender="bob@example.com", labels='["WORK","VIP"]'),
        _make_chunk("e3", index=0, thread_id="t-other", message_id="m3", date="2026-11-01T01:30:00", sender="carol@example.com", labels='["MISC"]'),
    ]
    db.index_chunks(chunks, replace=True)
    gen = manifests.read_active_manifest()["generation"]
    collection = db._get_collection()

    # read_thread_evidence uses sidecar directly without Chroma scans!
    with patch.object(collection, "get", side_effect=AssertionError("thread read must not scan Chroma")):
        thread_page = read_thread_evidence("t-alpha", limit=10)
    assert [row["email_id"] for row in thread_page["items"]] == ["e1", "e2"]
    assert thread_page["items"][1]["reply_parent_present_in_index"] is True
    assert thread_page["latest_dated_indexed_ids"] == ["e2"]
    with pytest.raises(EvidenceVersionMismatch):
        read_thread_evidence("t-alpha", source_version="wrong-gen")

    # compute_scoped_stats via sidecar must be bit-for-bit identical to plain list baseline!
    sidecar_rows = db.get_all_metadata()
    plain_rows = list(sidecar_rows)
    now = datetime(2026, 11, 2, 12, tzinfo=ny)
    for kw in (
        {"filters": {}, "generation": gen, "now": now},
        {"filters": {"sender": "alice", "date_hint": "2026-09-09"}, "generation": gen, "now": now},
        {"email_ids": ["e1", "e2", "missing"], "generation": gen, "now": now},
    ):
        clear_scoped_stats_cache()
        fast = compute_scoped_stats(sidecar_rows, **kw)
        baseline = compute_scoped_stats(plain_rows, **kw)
        assert fast == baseline

    # Verify unknown_date_emails counts ambiguous naive e3 when date_hint is absent!
    unfiltered = compute_scoped_stats(sidecar_rows, generation=gen, now=now)
    assert unfiltered["date_bucketing"]["unknown_date_emails"] == 1
    assert unfiltered["total_emails"] == 3

    # Verify repeat call hits bounded stats cache (zero sidecar SQLite opens).
    with patch.object(db, "_sidecar_scoped_stats_query", side_effect=AssertionError("must hit stats cache")):
        cached = compute_scoped_stats(sidecar_rows, generation=gen, now=now)
    assert cached == unfiltered


# ── 7. SEARCH_PAGES snapshot reuse & invalidation ────────────────────────────


def test_search_pages_reuse_owner_isolation_generation_and_ttl(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(evidence_pages.time, "monotonic", lambda: clock[0])

    pages = SearchPages(max_snapshots=4, ttl_seconds=60)
    rows = [
        with_visible_reference({"email_id": f"e{i}", "chunk_id": f"c{i}", "snippet": f"hit {i}", "source_version": "g1"})
        for i in range(6)
    ]
    fetch = Mock(return_value=rows)
    common = dict(query="budget", filters={"sender": "alice"}, generation="g1", owner="alice", limit=2, fetch=fetch)

    first = pages.page(**common)
    second = pages.page(**common)  # cursor=None repeat -> MUST reuse cached rows!
    assert fetch.call_count == 1
    assert first["resume_cursor"] != second["resume_cursor"]
    assert [r["email_id"] for r in second["items"]] == ["e0", "e1"]
    # Both fresh cursors paginate independently!
    cont = pages.page(**common, cursor=second["next_cursor"])
    assert [r["email_id"] for r in cont["items"]] == ["e2", "e3"]
    assert fetch.call_count == 1

    # Owner isolation: different owner MUST miss cache and call fetch!
    pages.page(**{**common, "owner": "bob"})
    assert fetch.call_count == 2

    # Generation change invalidates reuse!
    pages.page(**{**common, "generation": "g2"})
    assert fetch.call_count == 3

    # Reusing a snapshot does NOT extend its TTL past original created + ttl_seconds.
    clock[0] = 161.0
    pages.page(**common)
    assert fetch.call_count == 4

    # Unversioned / unstable generations must NEVER reuse across cursor=None calls.
    unv_fetch = Mock(return_value=rows)
    pages.page(**{**common, "generation": "unversioned", "fetch": unv_fetch})
    pages.page(**{**common, "generation": "unversioned", "fetch": unv_fetch})
    assert unv_fetch.call_count == 2


# ── 8. Manifest cache & invalidation ─────────────────────────────────────────


def test_manifest_cache_hits_and_invalidates_on_change(chroma_env, monkeypatch):
    db.index_chunks([_make_chunk("e1")], replace=True)
    manifests.clear_manifest_cache()

    first = manifests.read_active_manifest()
    first["generation"] = "tampered-copy"
    # Second read hits cache AND returns an isolated copy (not mutated!).
    with patch.object(manifests, "read_generation", side_effect=AssertionError("must hit manifest cache")):
        second = manifests.read_active_manifest()
    assert second["generation"] != "tampered-copy"

    # Changing config immediately invalidates compatibility check via fingerprint cache!
    with monkeypatch.context() as mp:
        mp.setattr(cfg, "CHUNK_SIZE", cfg.CHUNK_SIZE + 10)
        with pytest.raises(manifests.IndexCompatibilityError):
            manifests.read_active_manifest()

    # Publishing a new generation immediately invalidates active manifest cache.
    old_gen = second["generation"]
    db.index_chunks([_make_chunk("e1", content="updated body")], replace=True)
    new_manifest = manifests.read_active_manifest()
    assert new_manifest["generation"] != old_gen


# ── 9. Index generation sync_threshold=1, vectorized validation, delta BLOBs ─


def test_sync_threshold_preserved_and_vectorized_validation(chroma_env, monkeypatch):
    seen_configs = []
    real_get_or_create = chroma_env.get_or_create_collection

    def spy_get_or_create(name, **kwargs):
        seen_configs.append(kwargs.get("configuration"))
        return real_get_or_create(name, **kwargs)

    monkeypatch.setattr(chroma_env, "get_or_create_collection", spy_get_or_create)
    db.index_chunks([_make_chunk("e1")], replace=True)
    assert any(
        isinstance(c, dict) and (c.get("hnsw") or {}).get("sync_threshold") == 1
        for c in seen_configs
    )

    # Vectorized validation rejects bools, np.bool_, NaN, Inf, wrong dim, empty!
    for bad in (
        [[True, 0.0]],
        [[np.bool_(True), 0.0]],
        [[float("nan"), 0.0]],
        [[float("inf"), 0.0]],
        [[]],
        np.array([[True, False]]),
        np.array([[1.0, float("nan")]], dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            index_generation._validated_vectors(bad, 1, 2)

    valid_arr = np.array([[0.5, 0.5], [1.0, 0.0]], dtype=np.float32)
    out, dim = index_generation._validated_vectors(valid_arr, 2, 2)
    assert dim == 2 and len(out) == 2 and out[0] == pytest.approx([0.5, 0.5])


def test_index_delta_binary_float32_blobs_and_batched_classify(chroma_env):
    base_chunks = [
        _make_chunk("unchanged", content="same text"),
        _make_chunk("meta_only", content="same body text", labels='["INBOX"]'),
        _make_chunk("changed", content="old text"),
        _make_chunk("deleted", content="will be removed"),
    ]
    db.index_chunks(base_chunks, replace=True)
    active = manifests.read_active_manifest()
    collection = db._get_collection()

    with index_delta.verified_reuse_lookup(active, collection) as lookup:
        # Verify binary BLOB storage (4 floats * 4 bytes = 16 bytes) and temp PRAGMAs!
        row = lookup.connection.execute("SELECT typeof(vector), length(vector) FROM previous LIMIT 1").fetchone()
        assert row == ("blob", 16)
        assert lookup.connection.execute("PRAGMA synchronous").fetchone()[0] == 0
        assert lookup.connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "memory"

        reused_vec = lookup.vector(base_chunks[0])
        assert reused_vec == pytest.approx(_deterministic_vec("same text"), rel=1e-6)
        assert lookup.vector(_make_chunk("unchanged", content="different text")) is None

    # End-to-end batched classify counts via real build_index(replace=True)!
    incoming = [
        base_chunks[0],  # unchanged
        _make_chunk("meta_only", content="same body text", labels='["STARRED"]'),  # metadata_only
        _make_chunk("changed", content="new text"),  # changed
        _make_chunk("brand_new", content="brand new text"),  # new
    ]
    with collect_index_metrics() as metrics:
        db.index_chunks(incoming, replace=True)
    counts = metrics.to_dict()["counts"]
    assert counts["unchanged_emails"] == 1
    assert counts["metadata_only_emails"] == 1
    assert counts["changed_emails"] == 1
    assert counts["new_emails"] == 1
    assert counts["deleted_emails"] == 1
    assert counts["reused_chunks"] == 2
    assert counts["embedded_chunks"] == 2
