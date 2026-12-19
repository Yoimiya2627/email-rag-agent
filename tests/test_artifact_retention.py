import copy
from datetime import datetime, timezone
import json
import os
import time
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from scripts.artifact_retention import plan_retention, apply_retention
from scripts.state_maintenance import backup_states


def age_tree(path, age=1000):
    stamp = time.time() - age
    for member in path.rglob("*"):
        os.utime(member, (stamp, stamp))
    os.utime(path, (stamp, stamp))


def backup_fixture(tmp_path):
    root = tmp_path / "backups"
    root.mkdir()
    source = tmp_path / "source.json"
    source.write_text('[{"id":"synthetic"}]')
    target = root / "old"
    backup_states({}, target, service_stopped=True, artifacts={"corpus": source})
    manifest = json.loads((target / "manifest.json").read_text())
    manifest["created_at"] = datetime.fromtimestamp(time.time() - 2000, timezone.utc).isoformat()
    (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    age_tree(target)
    return root, source, target


def test_default_plan_is_read_only_and_apply_removes_only_verified_whole_backup(tmp_path):
    root, source, old = backup_fixture(tmp_path)
    (root / "unknown").mkdir()
    (root / "unknown" / "private.txt").write_text("keep")
    before = source.read_bytes()
    plan = plan_retention(root, "backup", before=time.time() - 100, service_stopped=True)
    assert old.exists() and plan["decisions"][0]["status"] == "eligible"
    result = apply_retention(plan, root=root, service_stopped=True)
    assert result["removed_directories"] == ["old"] and not old.exists()
    assert (root / "unknown" / "private.txt").read_text() == "keep" and source.read_bytes() == before


def test_recent_or_unmanifested_backup_members_are_kept(tmp_path):
    root, _, old = backup_fixture(tmp_path)
    file = old / "artifacts" / "corpus" / "data.json"
    os.utime(file, None)
    plan = plan_retention(root, "backup", before=time.time() - 100, service_stopped=True)
    assert plan["decisions"][0]["status"] == "keep"
    age_tree(old)
    (old / "unmanifested.txt").write_text("do not silently delete")
    plan = plan_retention(root, "backup", before=time.time() - 100, service_stopped=True)
    assert plan["decisions"][0]["status"] == "unknown"
    assert apply_retention(plan, root=root, service_stopped=True)["removed_directories"] == []


def test_tampered_plan_changed_artifact_and_wrong_root_fail_before_delete(tmp_path):
    root, _, old = backup_fixture(tmp_path)
    plan = plan_retention(root, "backup", before=time.time() - 100, service_stopped=True)
    changed = copy.deepcopy(plan)
    changed["decisions"][0]["path"] = "../outside"
    with pytest.raises(ValueError, match="hash"):
        apply_retention(changed, root=root, service_stopped=True)
    with pytest.raises(ValueError, match="root"):
        apply_retention(plan, root=tmp_path, service_stopped=True)
    (old / "artifacts" / "corpus" / "data.json").write_text("changed")
    with pytest.raises(ValueError, match="changed after"):
        apply_retention(plan, root=root, service_stopped=True)
    assert old.exists()


def test_reparse_and_explicit_inventory_budgets_fail_closed(tmp_path):
    root, source, _ = backup_fixture(tmp_path)
    with pytest.raises(ValueError, match="file/byte budget"):
        plan_retention(root, "backup", before=time.time() - 100, service_stopped=True, max_bytes=1)
    with pytest.raises(ValueError, match="directory/depth"):
        plan_retention(root, "backup", before=time.time() - 100, service_stopped=True, max_directories=1)
    try:
        (root / "link").symlink_to(source)
    except OSError:
        pytest.skip("Windows account cannot create symlinks")
    with pytest.raises(ValueError, match="symlinks"):
        plan_retention(root, "backup", before=time.time() - 100, service_stopped=True)


def test_only_explicit_isolated_eval_format_is_eligible(tmp_path):
    root = tmp_path / "evals"
    run = root / "run-1"
    run.mkdir(parents=True)
    report = {"schema_version": 2, "summary": {}, "records": [], "provenance": {
        "created_at": datetime.fromtimestamp(time.time() - 2000, timezone.utc).isoformat(),
        "evaluation_owner": "eval:synthetic", "run_dir": str(run.resolve())}}
    (run / "agent_eval.json").write_text(json.dumps(report))
    (run / "trace.jsonl").write_text('{}\n')
    age_tree(run)
    plan = plan_retention(root, "eval", before=time.time() - 100, service_stopped=True)
    assert plan["decisions"][0]["status"] == "eligible"
    assert apply_retention(plan, root=root, service_stopped=True)["removed_directories"] == ["run-1"]


def test_raw_reference_inventory_never_enables_deletion(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    (root / "capture.json").write_text(json.dumps({"format": "gmail-full-v1", "raw_sha256": "a" * 64}))
    refs = tmp_path / "references.json"
    refs.write_text(json.dumps({"format": 1, "raw_sha256": ["a" * 64]}))
    plan = plan_retention(root, "raw", before=time.time() - 100, reference_manifest=refs, service_stopped=True)
    assert plan["decisions"][0]["status"] == "referenced" and plan["deletion_supported"] is False
    with pytest.raises(ValueError, match="inventory-only"):
        apply_retention(plan, root=root, service_stopped=True)
    assert (root / "capture.json").exists()


def test_index_inventory_keeps_active_and_paused_and_marks_other_refs_unknown(tmp_path):
    root = tmp_path / "index"
    manifests = root / "index_manifests" / ("b" * 16)
    generations = manifests / "generations"
    generations.mkdir(parents=True)
    active, paused, old = "a" * 32, "b" * 32, "c" * 32
    (manifests / "active.json").write_text(json.dumps({"generation": active}))
    for generation, status in ((active, "ready"), (paused, "paused"), (old, "ready")):
        (generations / (generation + ".json")).write_text(json.dumps({"generation": generation, "status": status}))
    plan = plan_retention(root, "index", before=time.time() - 100, service_stopped=True)
    assert [row["status"] for row in plan["decisions"]] == ["referenced", "keep", "unknown"]
    with pytest.raises(ValueError, match="inventory-only"):
        apply_retention(plan, root=root, service_stopped=True)


def test_stop_attestation_is_required_even_for_explicit_apply(tmp_path):
    root, _, old = backup_fixture(tmp_path)
    with pytest.raises(ValueError, match="Stop API"):
        plan_retention(root, "backup", before=time.time() - 100)
    plan = plan_retention(root, "backup", before=time.time() - 100, service_stopped=True)
    with pytest.raises(ValueError, match="Stop API"):
        apply_retention(plan, root=root)
    assert old.exists()


def test_file_budget_stops_directory_iterator_before_materializing_all_entries(tmp_path, monkeypatch):
    root = tmp_path / "many-files"
    root.mkdir()
    for number in range(2):
        (root / f"f{number}").write_text("x")
    visited = []
    original = os.scandir
    @contextmanager
    def entries(path):
        if not isinstance(path, (str, Path)) or Path(path) != root:
            with original(path) as actual:
                yield actual
            return
        def many():
            for number in range(1000000):
                visited.append(number)
                yield SimpleNamespace(path=str(root / f"f{number}"))
        yield many()
    monkeypatch.setattr(os, "scandir", entries)
    with pytest.raises(ValueError, match="file/byte budget"):
        plan_retention(root, "backup", before=time.time() - 100, service_stopped=True, max_files=1)
    assert visited == [0, 1]


def _make_full_eval_run(run_dir: Path, eval_owner: str, *, session_owner: str | None = None, tool_owner: str | None = None):
    from api.sessions import SessionStore
    from core.tool_results import ToolResultStore

    run_dir.mkdir(parents=True)
    report = {
        "schema_version": 2,
        "summary": {"n_tasks": 1},
        "records": [{"id": "case-1", "evaluation_owner": eval_owner}],
        "provenance": {
            "created_at": datetime.fromtimestamp(time.time() - 2000, timezone.utc).isoformat(),
            "evaluation_owner": eval_owner,
            "run_dir": str(run_dir.resolve()),
        },
    }
    (run_dir / "agent_eval.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    (run_dir / "records.jsonl").write_text(
        json.dumps({"id": "case-1", "evaluation_owner": eval_owner}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run_dir / "trace.jsonl").write_text('{"event":"agent_start"}\n', encoding="utf-8")

    sessions = SessionStore(path=run_dir / "sessions.sqlite3")
    try:
        sessions.record_current_request(eval_owner, "eval:sess-1", text="查询测试", request_id="eval:req-1")
        if session_owner is not None:
            sessions.record_current_request(session_owner, "foreign:sess", text="污染会话", request_id="foreign:req")
    finally:
        sessions.repository.close()

    tool_store = ToolResultStore(run_dir / "tool_results.sqlite3")
    try:
        tool_store.put(
            owner=eval_owner,
            session="eval:sess-1",
            run="run-1",
            call_id="call-1",
            epoch=0,
            tool="email_stats",
            argument_hash="a" * 64,
            value={"total_emails": 5},
        )
        if tool_owner is not None:
            tool_store.put(
                owner=tool_owner,
                session="foreign:sess",
                run="run-2",
                call_id="call-2",
                epoch=0,
                tool="email_stats",
                argument_hash="b" * 64,
                value={"total_emails": 9},
            )
    finally:
        tool_store.close()

    age_tree(run_dir)


def test_eval_retention_accepts_isolated_sessions_tool_results_and_records_but_rejects_foreign_owners(tmp_path):
    root = tmp_path / "eval_retention_owners"

    # 1. Clean isolated run with sessions.sqlite3 + tool_results.sqlite3 + records.jsonl is eligible.
    clean_run = root / "run-clean"
    _make_full_eval_run(clean_run, "eval:clean123")

    # 2. sessions.sqlite3 contaminated with non-evaluation owner -> fail-closed 'unknown'.
    bad_sessions_run = root / "run-bad-sessions"
    _make_full_eval_run(bad_sessions_run, "eval:sess123", session_owner="local")

    # 3. tool_results.sqlite3 contaminated with non-evaluation owner -> fail-closed 'unknown'.
    bad_tools_run = root / "run-bad-tools"
    _make_full_eval_run(bad_tools_run, "eval:tool123", tool_owner="local")

    # 4. Corrupted SQLite DB or malformed records.jsonl -> fail-closed 'unknown' (never crashes sibling planning).
    corrupt_db_run = root / "run-corrupt-db"
    _make_full_eval_run(corrupt_db_run, "eval:corrupt123")
    (corrupt_db_run / "sessions.sqlite3").write_bytes(b"not-a-sqlite-database")
    age_tree(corrupt_db_run)

    bad_records_run = root / "run-bad-records"
    _make_full_eval_run(bad_records_run, "eval:records123")
    (bad_records_run / "records.jsonl").write_text('{"id":"x","evaluation_owner":"local"}\n', encoding="utf-8")
    age_tree(bad_records_run)

    plan = plan_retention(root, "eval", before=time.time() - 100, service_stopped=True)
    by_name = {d["path"]: d["status"] for d in plan["decisions"]}
    assert by_name == {
        "run-bad-records": "unknown",
        "run-bad-sessions": "unknown",
        "run-bad-tools": "unknown",
        "run-clean": "eligible",
        "run-corrupt-db": "unknown",
    }

    applied = apply_retention(plan, root=root, service_stopped=True)
    assert applied["removed_directories"] == ["run-clean"]
    assert not clean_run.exists()
    assert bad_sessions_run.exists()
    assert bad_tools_run.exists()
    assert corrupt_db_run.exists()
    assert bad_records_run.exists()
