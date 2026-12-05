"""Unit tests for Batch A Optimization 1 (output slimming, bounded_json, tool compaction) and settings defaults."""
from __future__ import annotations

import copy
import json
import os

import pytest

import config.settings as cfg
from agents.runtime import (
    RunContext,
    _result_view,
    add_evidence,
    bounded_json,
    normalize_tool_result,
    tool_error,
    use_run_context,
)
from core.context_budget import _conservative_token_estimate
from core.evidence import evidence_reference, text_hash, with_visible_reference
from core.evidence_pages import SearchPages
from core.session_repository import SessionRepository
from core.tool_compaction import (
    POLICY_VERSION,
    compact_tool_messages,
    validate_checkpoint_references,
)
from core.tool_results import ToolResultStore, trusted_result_scope


def _ctx(tmp_path):
    repo = SessionRepository(tmp_path / "sessions.db")
    repo.append_turns(
        "owner",
        "session",
        [{"turn_id": "t0", "query": "q", "answer": "a", "metadata": {"status": "success"}}],
        expected_revision=0,
    )
    return RunContext(
        owner_id="owner",
        session_id="session",
        run_id="run-1",
        session_repository=repo,
        context_epoch=repo.context_epoch("owner", "session"),
        tool_result_store=ToolResultStore(tmp_path / "results.db"),
    )


def _store_result(ctx, call_id: str, result: dict, *, tool: str = "search_emails"):
    ref = ctx.tool_result_store.put(
        **trusted_result_scope(ctx),
        call_id=call_id,
        tool=tool,
        argument_hash="a" * 64,
        value=result,
    )
    ctx.tool_result_refs[call_id] = ref
    return ref


def _tool_group(call_id: str, result: dict, *, tool: str = "search_emails"):
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": tool, "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(result, ensure_ascii=False, separators=(",", ":")),
        },
    ]


def _make_bloated_candidate(index: int, content: str = "", *, table_context: str = ""):
    body = content or (f"邮件正文片段 {index}: " + "测试内容" * 80)
    raw_meta = {
        "email_id": f"e{index}",
        "subject": f"主题 {index} 季度预算评审",
        "sender": f"sender{index}@example.invalid",
        "date": f"2026-04-2{index % 9}T09:00:00+08:00",
        "cc": "cc1@example.invalid, cc2@example.invalid",
        "references": "<msg1@example.invalid> <msg2@example.invalid>",
        "attachments": '[{"filename":"budget.xlsx","status":"not_read"}]',
        "decode_quality": '{"body":{"status":"no_signal","corrected":false}}',
        "source_start": 0,
        "source_end": len(body),
        "source_length": len(body),
        "index_generation": "gen-202604",
        "source_sha256": text_hash(body),
        "chunk_sha256": text_hash(body),
        "thread_id": f"thread-{index}",
        "labels": '["finance","q3"]',
        "extra_chroma_blob": "B" * 600,
    }
    if table_context:
        raw_meta["table_context"] = table_context
    ctx = RunContext()
    with use_run_context(ctx):
        add_evidence(
            [
                {
                    "email_id": f"e{index}",
                    "chunk_id": f"c{index}",
                    "content": body,
                    "score": 0.91,
                    "metadata": raw_meta,
                }
            ]
        )
    return ctx.evidence[(f"e{index}", f"c{index}")]


def test_settings_defaults_and_invariants():
    if "AGENT_TOOL_OUTPUT_LIMIT" not in os.environ:
        assert cfg.AGENT_TOOL_OUTPUT_LIMIT == 8000
    if "MODEL_CONTEXT_TOKENS" not in os.environ:
        assert cfg.MODEL_CONTEXT_TOKENS == 64000
    if "AGENT_MAX_STEPS" not in os.environ:
        assert cfg.AGENT_MAX_STEPS == 8
    if "RERANK_TOP_N" not in os.environ:
        assert cfg.RERANK_TOP_N == 3
    if "AGENT_CONTEXT_CHAR_LIMIT" not in os.environ:
        assert cfg.AGENT_CONTEXT_CHAR_LIMIT == 60000
    # Conservative upper-bound estimator remains strictly >= char length on multibyte text.
    sample = "中文预算审批报告 2026"
    assert _conservative_token_estimate(sample) > len(sample)
    assert _conservative_token_estimate("ascii-only-123") == len("ascii-only-123")


def test_result_view_slims_candidate_metadata_without_mutation_or_top_level_loss():
    table_ctx = '[{"table_id":"t1","row_id":"r1","status":"complete","partial_row":false,"cells":[]}]'
    c1 = _make_bloated_candidate(1, table_context=table_ctx)
    c2 = _make_bloated_candidate(2)
    original = normalize_tool_result("这是一段完整的邮件汇总摘要。")
    original["candidate_sources"] = [c1, c2]
    original["evidence_refs"] = [evidence_reference(c1), evidence_reference(c2)]
    snapshot = copy.deepcopy(original)

    view = _result_view(original)

    # Original object and nested metadata dicts must NEVER be mutated.
    assert original == snapshot

    assert len(view["candidate_sources"]) == 2
    first, second = view["candidate_sources"]
    assert set(first["metadata"]) == {"subject", "sender", "date", "table_context"}
    assert first["metadata"]["table_context"] == table_ctx
    assert set(second["metadata"]) == {"subject", "sender", "date"}
    assert "extra_chroma_blob" not in first["metadata"]
    assert "attachments" not in first["metadata"]
    assert "coverage" not in first["metadata"]

    # Every top-level provenance and coverage field remains intact.
    required_top_keys = (
        "email_id",
        "chunk_id",
        "source_version",
        "source_sha256",
        "chunk_sha256",
        "visible_start",
        "visible_end",
        "visible_hash",
        "offset_basis",
        "coverage",
    )
    for orig_row, slim_row in zip(snapshot["candidate_sources"], view["candidate_sources"]):
        for key in required_top_keys:
            assert slim_row[key] == orig_row[key]
    assert view["evidence_refs"] == snapshot["evidence_refs"]


def test_result_view_rounds_candidate_score_without_mutation_or_bool_coercion():
    c1 = _make_bloated_candidate(1)
    c1["score"] = 0.8123456789012345
    c2 = _make_bloated_candidate(2)
    c2["score"] = True  # bool is a subclass of int; must not be coerced/rounded
    c3 = _make_bloated_candidate(3)
    c3["score"] = 1
    original = normalize_tool_result("摘要文本")
    original["candidate_sources"] = [c1, c2, c3]
    snapshot = copy.deepcopy(original)

    view = _result_view(original)
    assert original == snapshot
    assert view["candidate_sources"][0]["score"] == 0.8123
    assert view["candidate_sources"][1]["score"] is True
    assert view["candidate_sources"][2]["score"] == 1 and type(view["candidate_sources"][2]["score"]) is int


def _realistic_search_row(index: int):
    snippet = f"邮件 {index} 摘要片段：" + ("预算审批进度说明。" * 10)  # ~100 chars
    return with_visible_reference(
        {
            "email_id": f"email_{1000 + index}",
            "chunk_id": f"email_{1000 + index}_chunk_0",
            "subject": f"季度项目评审通知 #{index}",
            "sender": f"manager{index} <m{index}@company.invalid>",
            "date": f"2026-04-2{index % 9}",
            "snippet": snippet,
            "snippet_truncated": False,
            "score": 0.9123,
            "source_version": "gen-20260429-000000-abcdef12",
            "source_sha256": text_hash(snippet + "-full"),
            "chunk_sha256": text_hash(snippet),
            "coverage": {
                "attachment_count": 0,
                "attachment_inventory_present": True,
                "attachment_inventory_status": "available",
                "decode_status": "unknown",
                "mailbox_sync_complete": "unknown",
                "scope": "indexed_text_only",
                "unread_attachments": 0,
            },
        }
    )


def _fake_result_ref(tool: str) -> dict:
    return {
        "result_id": "a" * 32,
        "content_hash": "b" * 64,
        "call_id": "step-1",
        "tool": tool,
        "argument_hash": "c" * 64,
        "bytes": 9999,
        "epoch": 0,
        "material_type": "historical_tool_result",
    }


def test_search_emails_five_items_fit_untruncated_under_8000_after_cursor_stripping():
    pages = SearchPages()
    common = dict(
        query="预算评审",
        filters={},
        generation="gen-20260429-000000-abcdef12",
        owner="owner",
        fetch=lambda: [_realistic_search_row(i) for i in range(12)],
    )
    page = pages.page(**common, limit=5)
    envelope = normalize_tool_result(page)
    envelope["evidence_refs"] = [evidence_reference(row) for row in page["items"]]
    envelope["result_ref"] = _fake_result_ref("search_emails")
    before = copy.deepcopy(envelope)

    # Confirm raw view WITH per-item continuation_cursor exceeds 8000 chars.
    raw_with_cursors = json.dumps(_result_view(envelope), ensure_ascii=False, separators=(",", ":"))
    assert len(raw_with_cursors) > 8000

    # bounded_json strips per-item continuation_cursor post-refresh so all 5 items fit untruncated.
    encoded = bounded_json(envelope, 8000)
    assert envelope == before
    assert len(encoded) <= 8000
    parsed = json.loads(encoded)
    assert not parsed.get("truncated")
    assert len(parsed["data"]["items"]) == 5
    assert len(parsed["evidence_refs"]) == 5
    assert all("continuation_cursor" not in row for row in parsed["data"]["items"])
    assert parsed["data"]["next_cursor"] == page["items"][4]["continuation_cursor"]
    assert parsed["data"]["resume_cursor"] == page["resume_cursor"]

    # Resuming with data["next_cursor"] lands exactly on item #5.
    next_page = pages.page(**common, limit=5, cursor=parsed["data"]["next_cursor"])
    assert next_page["items"][0]["email_id"] == "email_1005"


def test_search_emails_truncated_page_keeps_exact_next_cursor_while_stripping_item_cursors():
    pages = SearchPages()
    common = dict(
        query="预算评审",
        filters={},
        generation="gen-20260429-000000-abcdef12",
        owner="owner",
        fetch=lambda: [_realistic_search_row(i) for i in range(12)],
    )
    page = pages.page(**common, limit=12)
    envelope = normalize_tool_result(page)
    envelope["evidence_refs"] = [evidence_reference(row) for row in page["items"]]
    envelope["result_ref"] = _fake_result_ref("search_emails")

    encoded = bounded_json(envelope, 8000)
    assert len(encoded) <= 8000
    parsed = json.loads(encoded)
    assert parsed["truncated"] is True
    retained = parsed["data"]["items"]
    assert len(retained) == 5
    assert all("continuation_cursor" not in row for row in retained)
    assert parsed["data"]["next_cursor"] == page["items"][len(retained) - 1]["continuation_cursor"]

    resumed = pages.page(**common, limit=12, cursor=parsed["data"]["next_cursor"])
    assert resumed["items"][0]["email_id"] == f"email_{1000 + len(retained)}"


def test_summarize_emails_five_sources_realistic_sizes_preserve_all_five_refs_under_8000():
    def make_realistic_candidates():
        rows = []
        for i in range(5):
            row = _make_bloated_candidate(i, f"邮件{i}关键内容：" + ("项目进展说明。" * 14))
            row["source_version"] = "gen-20260429-000000-abcdef12"
            row["score"] = 0.8123456789012345 - i * 0.01
            rows.append(row)
        return rows

    # Case 1: Crisp summary (~850 chars) fits 100% untruncated with all 5 sources & refs.
    crisp = normalize_tool_result("综合摘要：" + ("核心结论与待办[email_1#c1]。" * 40))
    crisp["candidate_sources"] = make_realistic_candidates()
    crisp["evidence_refs"] = [evidence_reference(c) for c in crisp["candidate_sources"]]
    crisp["result_ref"] = _fake_result_ref("summarize_emails")
    enc_crisp = bounded_json(crisp, 8000)
    parsed_crisp = json.loads(enc_crisp)
    assert len(enc_crisp) <= 8000
    assert not parsed_crisp.get("truncated")
    assert parsed_crisp["data"] == crisp["data"]
    assert len(parsed_crisp["candidate_sources"]) == 5
    assert len(parsed_crisp["evidence_refs"]) == 5

    # Case 2: Medium summary (~1350 chars) preserves 100% of data AND all 5 sources/refs under 8000.
    medium = normalize_tool_result("详细摘要：" + ("关键进展与审批节点。" * 134))  # ~1345 chars
    medium["candidate_sources"] = make_realistic_candidates()
    medium["evidence_refs"] = [evidence_reference(c) for c in medium["candidate_sources"]]
    medium["result_ref"] = _fake_result_ref("summarize_emails")
    enc_med = bounded_json(medium, 8000)
    parsed_med = json.loads(enc_med)
    assert len(enc_med) <= 8000
    assert parsed_med["data"] == medium["data"]
    assert len(parsed_med["candidate_sources"]) == 5
    assert len(parsed_med["evidence_refs"]) == 5

    # Case 3: Long summary (~2150 chars) preserves ALL 5 sources/refs AND >= 1600 chars of data under 8000.
    long_text = "超长摘要：" + ("预算风险与跟进计划。" * 214)  # ~2145 chars
    long_res = normalize_tool_result(long_text)
    long_res["candidate_sources"] = make_realistic_candidates()
    long_res["evidence_refs"] = [evidence_reference(c) for c in long_res["candidate_sources"]]
    long_res["result_ref"] = _fake_result_ref("summarize_emails")
    enc_long = bounded_json(long_res, 8000)
    parsed_long = json.loads(enc_long)
    assert len(enc_long) <= 8000
    assert parsed_long["truncated"] is True
    assert len(parsed_long["data"]) >= 1600
    assert long_text.startswith(parsed_long["data"])
    assert len(parsed_long["candidate_sources"]) == 5
    assert len(parsed_long["evidence_refs"]) == 5
    for row, ref in zip(parsed_long["candidate_sources"], parsed_long["evidence_refs"]):
        assert row["content"]
        assert ref["email_id"] == row["email_id"]
        assert ref["visible_hash"] == text_hash(row["content"])
        assert ref["visible_end"] - ref["visible_start"] == len(row["content"])


def test_summarize_emails_five_sources_fit_within_8000_without_truncation():
    candidates = [_make_bloated_candidate(i, "摘要依据内容 " + "文" * 240) for i in range(5)]
    result = normalize_tool_result("综合摘要：" + "要点说明。" * 190)  # ~955 chars
    result["candidate_sources"] = candidates
    result["evidence_refs"] = [evidence_reference(c) for c in candidates]

    encoded = bounded_json(result, 8000)
    parsed = json.loads(encoded)
    assert len(encoded) <= 8000
    assert not parsed.get("truncated")
    assert parsed["data"] == result["data"]
    assert len(parsed["candidate_sources"]) == 5
    assert len(parsed["evidence_refs"]) == 5


def test_bounded_json_refined_item_ladder_preserves_intermediate_counts():
    items = [
        with_visible_reference(
            {
                "email_id": f"e{i}",
                "chunk_id": f"c{i}",
                "subject": f"S{i}",
                "snippet": "A" * 200,
                "source_version": "g1",
            }
        )
        for i in range(5)
    ]
    payload = normalize_tool_result(items)
    # Find a budget where 3 or 4 items fit, but all 5 do not.
    full_len = len(json.dumps(_result_view(payload), ensure_ascii=False, separators=(",", ":")))
    # Build target budget between 3-item size and 5-item size.
    three_only = copy.deepcopy(payload)
    three_only["data"] = items[:3]
    three_len = len(json.dumps(_result_view(three_only), ensure_ascii=False, separators=(",", ":")))
    limit = three_len + 180
    assert limit < full_len

    encoded = bounded_json(payload, limit)
    parsed = json.loads(encoded)
    assert len(encoded) <= limit
    assert parsed["truncated"] is True
    # Old ladder (50, 20, 10, 5, 2, 1) would drop straight from 5 to 2; new ladder keeps 3 or 4.
    assert len(parsed["data"]) in (3, 4)


def test_bounded_json_preserves_string_data_over_candidate_sources_on_truncation():
    summary_text = "核心结论：" + ("详细分析段落内容。" * 180)  # ~1625 chars
    candidates = [_make_bloated_candidate(i, f"来源{i}:" + "材料" * 220) for i in range(6)]
    result = normalize_tool_result(summary_text)
    result["candidate_sources"] = candidates
    result["evidence_refs"] = [evidence_reference(c) for c in candidates]
    before = copy.deepcopy(result)

    # Under a tight 3800-char limit, candidate_sources must be trimmed so data stays >= 1200 chars.
    encoded = bounded_json(result, 3800)
    parsed = json.loads(encoded)
    assert result == before
    assert len(encoded) <= 3800
    assert parsed["truncated"] is True
    assert parsed["status"] == "success"
    assert len(parsed["data"]) >= 1200
    assert summary_text.startswith(parsed["data"])
    assert 1 <= len(parsed["candidate_sources"]) < 6
    assert len(parsed["evidence_refs"]) == len(parsed["candidate_sources"])
    for row, ref in zip(parsed["candidate_sources"], parsed["evidence_refs"]):
        assert ref["email_id"] == row["email_id"]
        assert ref["visible_hash"] == text_hash(row["content"])
        assert ref["visible_end"] - ref["visible_start"] == len(row["content"])


def test_bounded_json_string_data_under_1200_stays_intact_when_candidates_trimmed():
    summary_text = "简明总结：" + ("关键事实。" * 180)  # ~905 chars (< 1200)
    candidates = [_make_bloated_candidate(i, f"来源{i}:" + "材料" * 220) for i in range(6)]
    result = normalize_tool_result(summary_text)
    result["candidate_sources"] = candidates
    result["evidence_refs"] = [evidence_reference(c) for c in candidates]

    encoded = bounded_json(result, 3200)
    parsed = json.loads(encoded)
    assert len(encoded) <= 3200
    assert parsed["truncated"] is True
    assert parsed["data"] == summary_text
    assert 1 <= len(parsed["candidate_sources"]) < 6


def test_bounded_json_tiny_budget_for_string_data_still_fails_closed():
    result = normalize_tool_result("摘要" * 600)
    result["candidate_sources"] = [_make_bloated_candidate(i) for i in range(3)]
    result["evidence_refs"] = [evidence_reference(c) for c in result["candidate_sources"]]

    encoded = bounded_json(result, 100)
    parsed = json.loads(encoded)
    assert len(encoded) <= 100
    assert parsed.get("status") != "success"


def test_compaction_deduplicates_source_coverage_preserving_distinct_signals_and_order(tmp_path):
    ctx = _ctx(tmp_path)
    cov_a = {
        "scope": "indexed_text_only",
        "attachment_inventory_status": "available",
        "attachment_count": 0,
        "unread_attachments": 0,
        "decode_status": "no_signal",
        "mailbox_sync_complete": "unknown",
    }
    # Same semantics as cov_a with different key insertion order.
    cov_a_reordered = {
        "decode_status": "no_signal",
        "mailbox_sync_complete": "unknown",
        "unread_attachments": 0,
        "attachment_count": 0,
        "attachment_inventory_status": "available",
        "scope": "indexed_text_only",
    }
    cov_suspect = {
        "scope": "indexed_text_only",
        "attachment_inventory_status": "available",
        "attachment_count": 1,
        "unread_attachments": 1,
        "decode_status": "suspect",
        "mailbox_sync_complete": "unknown",
    }
    cov_unknown = {
        "scope": "indexed_text_only",
        "attachment_inventory_status": "unknown",
        "attachment_count": None,
        "unread_attachments": None,
        "decode_status": "unknown",
        "mailbox_sync_complete": "unknown",
    }
    items = [
        {"email_id": f"e{i}", "chunk_id": f"c{i}", "subject": f"主题 {i}", "snippet": "正文" * 200, "coverage": cov}
        for i, cov in enumerate([cov_a, cov_a_reordered, cov_suspect, cov_a, cov_unknown, cov_suspect])
    ]
    res1 = normalize_tool_result({"page_kind": "search_candidates", "items": items, "coverage": {"scope": "selected_ranked_candidates"}})
    res2 = normalize_tool_result({"page_kind": "search_candidates", "items": items[:1]})
    ref1 = _store_result(ctx, "c1", res1)
    _store_result(ctx, "c2", res2)

    messages = (
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
        + _tool_group("c1", res1)
        + _tool_group("c2", res2)
    )
    compacted = compact_tool_messages(messages, ctx, keep_groups=1)
    stub = json.loads(compacted[3]["content"])
    assert stub["compaction_policy"] == POLICY_VERSION
    assert stub["result_ref"] == ref1
    assert stub["evidence_refs"] == []
    assert stub["material_type"] == "historical_tool_result"
    # First-seen order: page coverage, cov_a, cov_suspect, cov_unknown (duplicates removed).
    assert stub["source_coverage"] == [
        {"scope": "selected_ranked_candidates"},
        cov_a,
        cov_suspect,
        cov_unknown,
    ]


def test_compaction_skips_low_risk_readonly_error_and_compacts_later_groups(tmp_path):
    ctx = _ctx(tmp_path)
    err_res = tool_error("invalid_date_hint", "Unsupported date_hint.")
    ok1 = normalize_tool_result(
        {
            "page_kind": "search_candidates",
            "items": [
                {"email_id": "e1", "chunk_id": "c1", "subject": "项目预算", "snippet": "内容" * 400},
                {"email_id": "e2", "chunk_id": "c2", "subject": "周报汇总", "snippet": "内容" * 400},
            ],
        }
    )
    ok2 = normalize_tool_result({"page_kind": "email_text", "email_id": "e1", "subject": "项目预算", "body": "正文" * 500})
    _store_result(ctx, "c_err", err_res, tool="email_stats")
    ref_ok1 = _store_result(ctx, "c_ok1", ok1, tool="search_emails")
    _store_result(ctx, "c_ok2", ok2, tool="get_email")

    messages = (
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
        + _tool_group("c_err", err_res, tool="email_stats")
        + _tool_group("c_ok1", ok1, tool="search_emails")
        + _tool_group("c_ok2", ok2, tool="get_email")
    )
    compacted = compact_tool_messages(messages, ctx, keep_groups=1)

    # Error group stays intact verbatim.
    assert compacted[3]["content"] == messages[3]["content"]
    # Subsequent ok1 group IS compacted despite the earlier low-risk error.
    stub1 = json.loads(compacted[5]["content"])
    assert stub1["compaction_policy"] == POLICY_VERSION
    assert stub1["result_ref"] == ref_ok1
    assert "e1:项目预算" in stub1["compact_preview"]
    assert "e2:周报汇总" in stub1["compact_preview"]
    assert len(stub1["compact_preview"]) <= 280
    # Latest ok2 group stays intact with keep_groups=1.
    assert compacted[7]["content"] == messages[7]["content"]


@pytest.mark.parametrize(
    "blocking_tool,blocking_result",
    [
        ("search_emails", {"_tool_result": 1, "status": "unknown", "side_effect_state": "unknown", "error_code": "timeout"}),
        ("search_emails", {"_tool_result": 1, "status": "unknown", "side_effect_state": "none", "error_code": "timeout"}),
        ("search_emails", {"_tool_result": 1, "status": "error", "side_effect_state": "pending_approval", "error_code": "err"}),
        ("draft_reply", tool_error("tool_failed", "draft error")),
        ("send_email", {"_tool_result": 1, "status": "approval_required", "side_effect_state": "pending_approval", "data": {"approval_id": "a1"}}),
        ("nonexistent_tool", tool_error("unknown_tool", "unknown")),
    ],
)
def test_compaction_strictly_breaks_on_unknown_side_effect_or_non_low_risk_tools(tmp_path, blocking_tool, blocking_result):
    ctx = _ctx(tmp_path)
    ok1 = normalize_tool_result({"text": "mail " * 600})
    ok2 = normalize_tool_result({"text": "tail " * 600})
    _store_result(ctx, "c_ok1", ok1)
    _store_result(ctx, "c_ok2", ok2)

    messages = (
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
        + _tool_group("c_block", blocking_result, tool=blocking_tool)
        + _tool_group("c_ok1", ok1, tool="search_emails")
        + _tool_group("c_ok2", ok2, tool="search_emails")
    )
    assert compact_tool_messages(messages, ctx, keep_groups=0) == messages


def test_compaction_preview_kinds_and_strict_length_bound(tmp_path):
    ctx = _ctx(tmp_path)
    # 1. summarize_emails string data + candidate_sources
    summary_res = normalize_tool_result("这是第一段摘要结论，包含关键财务数据与时间节点。" * 40)
    summary_res["candidate_sources"] = [
        {"email_id": "e10", "chunk_id": "c10", "content": "x" * 300, "metadata": {"subject": "财务通知"}},
        {"email_id": "e11", "chunk_id": "c11", "content": "y" * 300, "metadata": {"subject": "审批意见"}},
    ]
    # 2. get_thread metadata
    thread_res = normalize_tool_result(
        {
            "page_kind": "thread_metadata",
            "thread_id": "th-99",
            "items": [
                {"email_id": f"e{i}", "subject": f"超长线程主题编号{i}-" + "字" * 40}
                for i in range(8)
            ],
        }
    )
    # 3. email_stats summary
    stats_res = normalize_tool_result(
        {
            "total_emails": 5000,
            "top5_senders": [
                {"sender": "alice@example.invalid", "count": 120},
                {"sender": "bob@example.invalid", "count": 90},
            ],
            "daily_counts": [{"date": f"2026-04-{d:02d}", "count": d} for d in range(1, 31)],
        }
    )
    # 4. Tiny payload smaller than the compaction stub itself -> must stay uncompacted.
    tiny_res = normalize_tool_result({"text": "short"})

    _store_result(ctx, "c_sum", summary_res, tool="summarize_emails")
    _store_result(ctx, "c_thr", thread_res, tool="get_thread")
    _store_result(ctx, "c_stats", stats_res, tool="email_stats")
    _store_result(ctx, "c_tiny", tiny_res, tool="email_stats")

    messages = (
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
        + _tool_group("c_sum", summary_res, tool="summarize_emails")
        + _tool_group("c_thr", thread_res, tool="get_thread")
        + _tool_group("c_stats", stats_res, tool="email_stats")
        + _tool_group("c_tiny", tiny_res, tool="email_stats")
    )
    compacted = compact_tool_messages(messages, ctx, keep_groups=0)

    # Verify summarize_emails stub
    sum_stub = json.loads(compacted[3]["content"])
    assert len(compacted[3]["content"]) < len(messages[3]["content"])
    assert sum_stub["evidence_refs"] == []
    assert sum_stub["material_type"] == "historical_tool_result"
    assert len(sum_stub["compact_preview"]) <= 280
    assert "这是第一段摘要结论" in sum_stub["compact_preview"]
    assert "e10" in sum_stub["compact_preview"]

    # Verify get_thread stub
    thr_stub = json.loads(compacted[5]["content"])
    assert len(compacted[5]["content"]) < len(messages[5]["content"])
    assert len(thr_stub["compact_preview"]) <= 280
    assert "th-99" in thr_stub["compact_preview"]

    # Verify email_stats stub
    stats_stub = json.loads(compacted[7]["content"])
    assert len(compacted[7]["content"]) < len(messages[7]["content"])
    assert "total_emails=5000" in stats_stub["compact_preview"]

    # Verify tiny payload was NOT expanded by compaction
    assert compacted[9]["content"] == messages[9]["content"]


def test_compaction_shrinks_or_omits_preview_to_guarantee_strict_size_reduction(tmp_path):
    ctx = _ctx(tmp_path)
    probe = normalize_tool_result({"text": "P" * 1000})
    probe_ref = _store_result(ctx, "c_probe", probe, tool="get_tool_result")
    base_stub = {
        "_tool_result": 1,
        "status": "success",
        "side_effect_state": "none",
        "error_code": None,
        "result_ref": probe_ref,
        "compaction_policy": POLICY_VERSION,
        "material_type": "historical_tool_result",
        "evidence_refs": [],
        "coverage": "Original output omitted; use get_tool_result to read snapshot; reread get_email for current citations.",
        "source_coverage": [],
    }
    base_len = len(json.dumps(base_stub, ensure_ascii=False, separators=(",", ":")))
    envelope_overhead = len(json.dumps(normalize_tool_result({"text": ""}), ensure_ascii=False, separators=(",", ":")))

    # Case A: original is ~80 chars longer than base_stub -> full 200-char preview won't fit,
    # so preview must be shrunk to fit strictly under len(original).
    shrink_text_len = max(210, base_len - envelope_overhead + 80)
    res_shrink = normalize_tool_result({"text": "S" * shrink_text_len})
    _store_result(ctx, "c_shrink", res_shrink, tool="get_tool_result")

    # Case B: original is ~12 chars longer than base_stub -> even a tiny preview won't fit,
    # so compact_preview must be omitted while still compacting strictly under len(original).
    omit_text_len = max(210, base_len - envelope_overhead + 12)
    res_omit = normalize_tool_result({"text": "O" * omit_text_len})
    _store_result(ctx, "c_omit", res_omit, tool="get_tool_result")

    messages = (
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
        + _tool_group("c_shrink", res_shrink, tool="get_tool_result")
        + _tool_group("c_omit", res_omit, tool="get_tool_result")
    )
    compacted = compact_tool_messages(messages, ctx, keep_groups=0)

    # Shrink branch
    assert len(compacted[3]["content"]) < len(messages[3]["content"])
    shrink_stub = json.loads(compacted[3]["content"])
    assert shrink_stub["compaction_policy"] == POLICY_VERSION
    assert "compact_preview" in shrink_stub
    assert 0 < len(shrink_stub["compact_preview"]) < 200

    # Omit branch
    assert len(compacted[5]["content"]) < len(messages[5]["content"])
    omit_stub = json.loads(compacted[5]["content"])
    assert omit_stub["compaction_policy"] == POLICY_VERSION
    assert "compact_preview" not in omit_stub


def test_compaction_parallel_mixed_group_rules(tmp_path):
    ctx = _ctx(tmp_path)
    ok_res = normalize_tool_result({"text": "payload " * 500})
    err_res = tool_error("invalid_page_offset", "start exceeds length")
    _store_result(ctx, "c_later", ok_res, tool="search_emails")

    # Parallel group with two low-risk tools (one error, one success) skips group and compacts later group.
    parallel_low_risk = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "p1", "type": "function", "function": {"name": "get_email", "arguments": "{}"}},
                {"id": "p2", "type": "function", "function": {"name": "search_emails", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "p1", "content": json.dumps(err_res)},
        {"role": "tool", "tool_call_id": "p2", "content": json.dumps(ok_res)},
    ]
    messages = (
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
        + parallel_low_risk
        + _tool_group("c_later", ok_res, tool="search_emails")
    )
    compacted = compact_tool_messages(messages, ctx, keep_groups=0)
    assert compacted[3]["content"] == messages[3]["content"]
    assert compacted[4]["content"] == messages[4]["content"]
    assert json.loads(compacted[6]["content"])["compaction_policy"] == POLICY_VERSION

    # Parallel group mixing a low-risk error with a medium-risk tool strictly breaks (no later compaction).
    parallel_mixed_risk = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "m1", "type": "function", "function": {"name": "get_email", "arguments": "{}"}},
                {"id": "m2", "type": "function", "function": {"name": "draft_reply", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "m1", "content": json.dumps(err_res)},
        {"role": "tool", "tool_call_id": "m2", "content": json.dumps(err_res)},
    ]
    blocked_messages = (
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
        + parallel_mixed_risk
        + _tool_group("c_later", ok_res, tool="search_emails")
    )
    assert compact_tool_messages(blocked_messages, ctx, keep_groups=0) == blocked_messages


def test_compaction_keep_groups_zero_and_checkpoint_validation(tmp_path):
    ctx = _ctx(tmp_path)
    res1 = normalize_tool_result({"page_kind": "email_text", "email_id": "e1", "subject": "汇报", "body": "正文" * 500})
    res2 = normalize_tool_result({"page_kind": "email_text", "email_id": "e2", "subject": "确认", "body": "详情" * 500})
    ref1 = _store_result(ctx, "c1", res1, tool="get_email")
    ref2 = _store_result(ctx, "c2", res2, tool="get_email")

    messages = (
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
        + _tool_group("c1", res1, tool="get_email")
        + _tool_group("c2", res2, tool="get_email")
    )
    # First pass with keep_groups=1 compacts only c1.
    after_keep1 = compact_tool_messages(messages, ctx, keep_groups=1)
    assert json.loads(after_keep1[3]["content"])["compaction_policy"] == POLICY_VERSION
    assert after_keep1[5]["content"] == messages[5]["content"]
    assert ctx.context_metrics["compacted_tool_results"] == 1

    # Second pass with keep_groups=0 (budget fallback) compacts c2 cleanly without re-counting c1.
    after_keep0 = compact_tool_messages(after_keep1, ctx, keep_groups=0)
    assert after_keep0[3]["content"] == after_keep1[3]["content"]
    stub2 = json.loads(after_keep0[5]["content"])
    assert stub2["compaction_policy"] == POLICY_VERSION
    assert stub2["result_ref"] == ref2
    assert stub2["evidence_refs"] == []
    assert "e2:确认" in stub2["compact_preview"]
    assert ctx.context_metrics["compacted_tool_results"] == 2

    # Checkpoint v2 validation still passes with compacted stubs containing compact_preview.
    checkpoint = {
        "version": 2,
        "compaction_policy": POLICY_VERSION,
        "owner_id": ctx.owner_id,
        "session_id": ctx.session_id,
        "context_epoch": ctx.context_epoch,
        "run_id": ctx.run_id,
        "tool_result_refs": {"c1": ref1, "c2": ref2},
        "messages": after_keep0,
        "steps": [
            {"tool_call_id": "c1", "result_ref": ref1},
            {"tool_call_id": "c2", "result_ref": ref2},
        ],
    }
    validate_checkpoint_references(checkpoint, ctx)
