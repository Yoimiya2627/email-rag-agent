# 状态机显式化后续待修复与验收清单（2026-12-05）

> **背景**：首轮与次轮改造已落地 [core/state_machines.py](../core/state_machines.py)（收口全部 18 个隐式状态机 + 1 个显式 `self_rag` 工作流）、`/system/state-machines` 与只读 `/system/state-summary` 端点、API/工具 `state_info` 注入及前后端联动。
>
> **最新状态（2026-12-05 后续加固、终审复核与真实 DeepSeek 评测完成）**：第一部分全部 7 项（P1-1 ~ P3-1）及全部复核加固项均已修复并补充回归/压测用例；`.venv` 下全量离线测试 `scripts/offline_tests.py` **2,199 passed / 3 skipped / 190 subtests passed**（其中 [tests/test_state_machines.py](../tests/test_state_machines.py) **35 passed**，6 子系统多线程并发压测连续通过），全部 30 个触及文件 `ruff check` **0 告警**；第二部分已完成真实 `uvicorn` 预热与状态摘要联调、真实 MCP Streamable HTTP 传输验证、Streamlit 无头启动冒烟、**真实 DeepSeek 付费 API 评测**（12 题实时 RAG 组合评测 12/12 通过；105 题完整 Agent 评测跑完 105/105，0 状态机异常 / 0 禁调违规 / 4 次 `send_email` 均单次创建 `pending` 审批且 0 误重试，门禁未达 80% 阈值原因已归因记录），仅剩需交互式浏览器与 Docker 宿主机条件的项目标注跳过原因。

---

## 一、待修复与加固问题清单（离线可修复 + 可自动化验收）

### [已完成] P1-1：审批写端点每请求新建 `ApprovalStore()`，高并发/轮询下存在 Windows SQLite 句柄压力
- **完成记录**：
  - 在 [agents/approvals.py](../agents/approvals.py) 新增 `_ApprovalSQLitePool.close_idle()` 与 `ApprovalStore.close_thread()` / `close_idle()`，并在初始化失败时显式释放连接池；
  - 在 [api/main.py](../api/main.py) 引入按 `(resolved_raw_path, resolved_db_path, ttl, legacy_ident)` + `_file_identity(db_path)` 缓存的 `_approval_store()` 上下文管理器与 `clear_approval_store_cache()`（在 `lifespan` 关闭时联动清理），每次请求退出时通过 `close_thread()` 确定性释放当前线程 SQLite 句柄；并发路径切换时在锁内复核当前配置防止旧路径回写覆盖新缓存，且兼容测试中 monkeypatch `cfg.APPROVAL_STORE_PATH` 与 `api.ApprovalStore`；同步在 [agents/tools.py](../agents/tools.py) `send_email()` 中确定性调用 `close_thread()`；
  - 新增回归测试 `test_approval_endpoints_reuse_store_and_release_windows_handles_on_path_switch` 与 `test_review_hardening_sessions_readonly_approval_race_and_edge_guards`（覆盖 4 个端点 + 8 线程并发轮询 + 并发初始化路径切换不覆盖新缓存 + 立即切换路径并 `shutil.rmtree` 删除旧目录无 `WinError 32`）。
- **位置**：[api/main.py](../api/main.py) 第 1574、1589、1599、1612 行（`list_agent_approvals`、`approve_agent_action`、`reject_agent_action`、`reconcile_agent_action`）
- **现状与风险**：`/system/state-summary` 已改为短生命周期 `?mode=ro` 连接并显式 `close()`，但原有 `/agent/approvals*` 四个端点仍每次请求直接实例化全新的 `ApprovalStore()`，依赖 GC `weakref.finalize` 释放内部 `_ApprovalSQLitePool`。在 Windows 上高频轮询或临时目录清理场景可能触发文件句柄滞留（`WinError 32`）与重复 WAL/schema 初始化开销。
- **修复建议**：
  - 参照 [api/mailbox_routes.py](../api/mailbox_routes.py) 的 `_STORE_CACHE_LOCK` 模式，在 `api/main.py` 引入按解析后路径（resolved path + 文件身份）缓存的 `_approval_store()` 获取器，或确保短生命周期实例在请求结束/路径切换时显式关闭连接池；
  - 必须兼容现有测试中直接 `monkeypatch.setattr(cfg, "APPROVAL_STORE_PATH", ...)` 切换临时库文件的写法，避免跨测试串库或清理 `tmp_path` 报 `PermissionError`。
- **验收标准**：
  1. 连续调用 `/agent/approvals` + `/approve` + `/reject` + `/reconcile` 后，立即切换 `cfg.APPROVAL_STORE_PATH` 并删除旧临时目录无 `WinError 32`；
  2. 既有 `tests/test_approvals*.py`、`tests/test_api*.py` 及全量离线测试全部通过。

### [已完成] P1-2：审批人工核对表单在已观测 `draft_id` 时仍展示不可用选项且未预填草稿 ID（UX 与后端规则未完全对齐）
- **完成记录**：
  - 在 [frontend/app.py](../frontend/app.py) `_render_approvals` 中按 `allowed_actions` / `blocked_actions`（同时兼容字典与紧凑字符串格式）与已观测 `result.draft_id` 动态过滤可选核对结论（阻断 `reconcile_not_executed` 时移除「已确认没有执行」并展示阻断原因），将 `result.draft_id` 预填为 `st.text_input` 默认值并在提交时清理首尾空白；
  - 新增 `AppTest` 单元测试 `test_frontend_reconcile_form_blocks_not_executed_and_prefills_observed_draft_id`（覆盖含/不含 `result.draft_id` 两种场景与提交「已找到草稿」全流程）。
- **位置**：[frontend/app.py](../frontend/app.py) 第 782–796 行（`_render_approvals` 核对表单）
- **现状与风险**：当 `unknown`/`executing` 审批记录已包含 `result.draft_id` 时，`describe_approval_state()` 已正确将 `reconcile_not_executed` 列入 `blocked_actions`（`draft_already_observed`）并在 `next_step` 提示核对草稿；但 Streamlit 前端 `st.selectbox('核对结论', ['仍无法确认', '已找到草稿', '已确认没有执行'])` 仍允许用户选择「已确认没有执行」，且 `已找到的草稿ID` 输入框未自动预填已观测到的 `result.draft_id`，导致用户提交后才被后端 400 拒绝。
- **修复建议**：
  - 根据 `info['allowed_actions']` / `info['blocked_actions']` 动态决定可选核对结论（当 `reconcile_not_executed` 被阻断时过滤掉「已确认没有执行」并显示阻断说明），并在存在已观测 `item.get('result', {}).get('draft_id')` 时作为 `st.text_input` 的默认值预填；
  - 保持不破坏现有 `tests/test_frontend*.py` 与 `tests/test_state_machines.py` 的断言。
- **验收标准**：
  1. 新增 `AppTest` 单元测试：构造含 `result.draft_id` 的 `unknown` 审批记录，断言界面不提供「已确认没有执行」（或显式提示阻断）、草稿 ID 输入框默认带出观测值；
  2. 提交「已找到草稿」核对流程正常通过且无异常。

### [已完成] P1-3：彻底只读目录/只读介质下的 WAL 数据库读取降级与错误信息透明度
- **完成记录**：
  - 在 [api/main.py](../api/main.py) 引入统一 fail-closed 路径探针 `_coerce_fs_path()` 与 `_probe_regular_file()`，使 `_approval_attention_summary`、`_job_attention_summary` 与 `_readonly_session_epochs` 均严格区分「库文件不存在（`store_initialized: False`）」与「库文件存在但只读打开/解析失败、路径非法（`None`/空白/空字节/Windows `WinError 123`）、目标为目录或损坏符号链接、父路径为普通文件（`store_initialized: True, status: 'unavailable', error_code: <ExceptionType>`，不含路径或原始异常文本）」，采用 fail-closed 策略将其纳入 `/system/state-summary` 的 `attention_items` 并将 `attention_required` 置为 `True`（绝不返回 HTTP 500 或 fail-open）；`_readonly_session_epochs()` 严格以 `?mode=ro` 读取 `sessions.sqlite3`（不创建缺省文件、损坏/不可读时 fail-closed），并通过 `inspect.getattr_static` 校验 `SessionRepository` 的 `context_epoch`/`_connect` 及 `_pool`（`SQLiteConnectionPool` 类型、`connection`/`_acquire`/`_open` 与 `path` 一致性）与 `_is_memory_sqlite_path()` 完整兼容实例/类/Mixin 级 monkeypatch、子类覆写、替换 `_pool` 及 `:memory:` / `file::memory:` / `mode=memory` 内存库路径；同步加固旧版 `approvals.json` 含非对象元素时的 fail-closed 行为；
  - 新增单元测试 `test_state_summary_fails_closed_when_existing_stores_unreadable_in_readonly_wal`、`test_review_hardening_sessions_readonly_approval_race_and_edge_guards` 与 `test_readonly_session_epochs_respects_class_patch_subclass_and_memory_paths`。
- **位置**：[api/main.py](../api/main.py) 第 385–395 行（`_open_readonly_sqlite`）、第 397–520 行（`_approval_attention_summary` / `_job_attention_summary`）
- **现状与风险**：当前 `_open_readonly_sqlite` 使用 `?mode=ro`，在「文件 `0444` 但父目录可写」场景已验证通过；但如果数据库处于**目录本身不可写**的只读卷/只读挂载（如 Docker `:ro` 卷）且 DB 为 WAL 模式尚无 `-shm`，SQLite 打开 `?mode=ro` 会抛 `sqlite3.OperationalError`，进而被静默降级为 `store_initialized: False`，可能掩盖真实待审批/待恢复项。
- **修复建议**：
  - 区分「库文件不存在（`store_initialized: False`）」与「库文件存在但只读打开失败（如返回 `store_initialized: True, status: 'unavailable', error_code: ...` 并纳入 `attention_items`）」，避免 fail-open 误报为 0 待办；
  - 如在纯快照/只读无写权限目录失败，谨慎评估是否仅在无并发写者场景回退 `immutable=1`，或显式 fail-closed 告警（优先 fail-closed，绝不静默报 0）。
- **验收标准**：
  1. 单元测试模拟 `_open_readonly_sqlite` 抛出 `sqlite3.OperationalError` 且库文件存在时，`/system/state-summary` 不静默返回 `store_initialized: False` 且 `attention_required` 为 `True`；
  2. 保持原「库文件不存在时返回 `store_initialized: False` 且不创建文件」行为不变。

### [已完成] P2-1：补齐剩余 5 个已注册状态机的运行时 `validate_transition()` 守卫
- **完成记录**：
  - `imap_message`（[core/mail_sync.py](../core/mail_sync.py)）：在 `snapshot`（兼容非整数 UID 与整型 `uidvalidity`）、`reconcile_folders`、`save` 接入 `IMAP_MESSAGE_MACHINE.validate_transition()`，并在 [core/state_machines.py](../core/state_machines.py) 补录合法业务边 `restore_present`（`archived -> parsed/failed`）；
  - `gpu_slot`（[core/gpu_runtime.py](../core/gpu_runtime.py)）：在 `register_model`（含 `model=None` 注销与 `draining` 态校验）、`unregister_model`、`release_all`、`_fallback_active_lease_to_cpu`、`_acquire_cpu_slot`、`lease`（含 `mark_draining`/`drain_cancelled`/`evict_to_cpu`/回滚）、`_release_slot` 接入 `GPU_SLOT_MACHINE.validate_transition()`，保持零顶层 `torch/numpy` 导入；
  - `session_cache`（[api/sessions.py](../api/sessions.py)）：为 `_Session` 增加派生 `state` 属性，在 `turn` 进入/提交/回滚与 `clear(invalidate_active=True)` 接入 `SESSION_CACHE_MACHINE.validate_transition()`（并保障并发重复 `clear` 幂等）；
  - `gmail_sync`（[scripts/sync_gmail_readonly.py](../scripts/sync_gmail_readonly.py)）：在 `_sync_gmail_locked` 校验初始落盘状态并在 `checkpoint()` 接入 `GMAIL_SYNC_MACHINE.validate_transition()`，核对并补录崩溃恢复与首轮列表失败的合法边（`list_page` 支持从 `running` 恢复、`abort_on_error` 支持从既有休止状态中止）；
  - `mail_search_index`（[core/mail_search.py](../core/mail_search.py)）：在 `ensure`、`update`（O(1) 单行版本校验，无全表扫描，拦截未就绪/版本不匹配下的非法 `update`，并区分锁/IO 异常透传 `MailSearchError('index_write_failed')`）、`status` 接入 `MAIL_SEARCH_INDEX_MACHINE.validate_transition()`；
  - 新增单元测试 `test_remaining_five_state_machines_enforce_runtime_transitions`（覆盖 5 个状态机的正常流转、非法转换拦截及 `gpu_runtime.py` AST 零 `torch/numpy` 顶层导入检查）。
- **位置**：
  - `imap_message`：[core/mail_sync.py](../core/mail_sync.py) 第 257、275、324 行（`snapshot`、`reconcile_folders`、`save`）
  - `gpu_slot`：[core/gpu_runtime.py](../core/gpu_runtime.py) 第 559–790 行（`_ModelSlot` 驻留/迁移/排空/驱逐转换）
  - `session_cache`：[api/sessions.py](../api/sessions.py) 第 21、124–245 行（`turn` 进入/提交/回滚与 `delete` 失效转换）
  - `gmail_sync`：[scripts/sync_gmail_readonly.py](../scripts/sync_gmail_readonly.py) 第 237–423 行（`checkpoint()` 状态落盘）
  - `mail_search_index`：[core/mail_search.py](../core/mail_search.py) 第 124、170、196 行（`ensure`、`update`、`status`）
- **现状与风险**：当前 18 个隐式状态机中已有 13 个在运行时或主存储路径接入了 `validate_transition()`；上述 5 个目前仅依赖声明目录与单测，尚未在关键状态变迁处做运行时防漂移校验。
- **修复建议**：
  - 在不引入热路径额外 SQL 查询、不增加冷启动依赖（如 `gpu_runtime.py` 保持零 `torch` 顶层导入）、不改变异常语义的前提下，为这 5 个状态机接入轻量 `validate_transition()` 校验；
  - 若发现实际业务存在合法但未声明的边，先核对业务语义再补充至 [core/state_machines.py](../core/state_machines.py)，严禁盲目放宽不变量。
- **验收标准**：
  1. 在 [tests/test_state_machines.py](../tests/test_state_machines.py) 扩展运行时转换测试，覆盖上述 5 个状态机的正常流转与非法转换拦截；
  2. 确认 [core/gpu_runtime.py](../core/gpu_runtime.py) 仍无顶层 `torch/numpy` 导入，全量离线测试全部通过。

### [已完成] P2-2：`_readonly_legacy_chroma_count()` 对未来 ChromaDB 内部表结构变更的韧性
- **完成记录**：
  - 在 [api/main.py](../api/main.py) `_readonly_legacy_chroma_count()` 与 `_readonly_index_summary()` 中通过 `_coerce_fs_path()` + `_probe_regular_file()` 将 `CHROMA_PERSIST_DIR` 路径解析（含 `None`/空白/空字节/Windows `WinError 123`）、`CHROMA_PERSIST_DIR` 为普通文件、`chroma.sqlite3` 为目录或损坏符号链接及 `OSError` 统一纳入 fail-closed 保护，并在 `_readonly_index_summary()` 对 `_readonly_legacy_chroma_count()` 补充异常兜底；当 `chroma.sqlite3` 无法安全探测/读取（含 Windows 实机 ACL 拒绝读取目录验证），或存在且非空、缺少 `{'collections', 'segments', 'embeddings'}` 三张旧表但包含任意非空业务表时返回 `None`，走 `LegacyIndexUnreadable` → `index_unavailable` + `attention_required: True` 安全 fail-closed（绝不返回 HTTP 500）；0 字节/空库/无文件仍返回 `index_empty`；
  - 新增单元测试 `test_readonly_legacy_chroma_resilience_against_unknown_schema` 与 `test_state_summary_legacy_chroma_oserror_fails_closed_without_500`。
- **位置**：[api/main.py](../api/main.py) 第 523–550 行
- **现状与风险**：当不存在 `active.json` 但存在 `chroma.sqlite3` 时，`_readonly_legacy_chroma_count()` 依赖 Chroma 内部表 `collections / segments / embeddings`；若未来 ChromaDB 升级改名内部表，函数会返回 `0`（误判为 `index_empty` 而非 `unavailable/legacy`）。
- **修复建议**：
  - 当 `chroma.sqlite3` 存在且体积非空，但未发现 `{'collections', 'segments', 'embeddings'}` 三张表且数据库中存在其他非空业务表时，返回 `None`（走 `LegacyIndexUnreadable` → `index_unavailable` + `attention_required: True`），实现安全 fail-closed。
- **验收标准**：
  1. 单元测试构造含未知表结构的 `chroma.sqlite3`（无 `active.json`），验证 `/system/state-summary` 返回 `index_unavailable` 与 `attention_required: True`；
  2. 空库或无 `chroma.sqlite3` 仍返回 `index_empty`。

### [已完成] P2-3：多线程并发压力测试验证 `validate_transition()` 守卫无竞态误伤
- **完成记录**：
  - 并发审计中为 [core/jobs.py](../core/jobs.py) `JobStore.cancel()` 补充 `BEGIN IMMEDIATE`，消除 `SELECT status` + `validate_transition` + `UPDATE` 的 TOCTOU 窗口；在 [core/mail_schedule.py](../core/mail_schedule.py) `MailScheduleStore.upsert()` 补齐 `MAIL_SCHEDULE_MACHINE.validate_transition()` 校验并修正 `blocked/disabled -> active`（残留未清理 `operation_key`）合法边；
  - 在 [tests/test_state_machines.py](../tests/test_state_machines.py) 新增 `test_multithreaded_concurrency_stress_has_zero_spurious_invalid_transitions`，覆盖 6 个并发子系统（`core.reranker` 12 线程、`agents.approvals.ApprovalStore` 8 线程、`core.jobs.JobStore` 8 线程、`core.mail_schedule.MailScheduler` 6 线程含失败/重试/配置并发切换、`api.sessions.SessionStore` 6 线程含 `invalidate_active`、`core.gpu_runtime.GPUModelCoordinator` 10 线程模拟 4GB CUDA 驱逐/排空/OOM 回退），连续 5 轮 5/5 稳定通过且 Windows 临时目录清理 0 `PermissionError`。
- **位置**：[core/reranker.py](../core/reranker.py)、[core/mail_schedule.py](../core/mail_schedule.py)、[agents/approvals.py](../agents/approvals.py)、[core/jobs.py](../core/jobs.py)
- **现状与风险**：虽然已通过单线程功能测试，但尚未针对新接入的 `validate_transition()` 进行高并发多线程交错测试（例如：多个线程并发触发熔断器 `half_open` 探测与 `reset_circuit_breaker()`、并发 `approve`/`reject`/`cancel`/`resume`）。
- **修复建议**：
  - 在 [tests/test_state_machines.py](../tests/test_state_machines.py)（或独立并发测试文件）添加多线程压测用例，确保高并发下不会因竞态抛出意外的 `InvalidStateTransition`（仅允许正常的业务冲突异常如 `ValueError` / `JobConflict`）。
- **验收标准**：
  1. 多线程并发压测连续多轮稳定通过，0 偶发 `InvalidStateTransition`；
  2. Windows 下无 SQLite 锁死或句柄泄漏。

### [已完成] P3-1：清理已触及旧文件中的历史 Lint 债与行尾符状态
- **完成记录**：
  - 全局检索 `tests/` 及源码确认无任何 monkeypatch 或反射引用后，清理 `api/main.py`、`agents/tools.py`、`core/index_generation.py`、`core/mail_sync.py`、`core/memory.py`、`core/session_state.py` 中的 `F401` 未使用导入；将 `api/main.py` 三个无循环依赖的路由导入移至文件顶部，`agents/tools.py` 存在循环依赖的 `tool_registry` 导入显式标注 `# noqa: E402`；拆平 `api/main.py`、`frontend/app.py`、`frontend/context_view.py`、`core/session_candidates.py`、`core/session_repository.py`、`core/session_state.py`、`core/session_summary.py` 全部 `E701`/`E702`；
  - `git checkout -- core/cleaner.py core/html_tables.py` 还原纯行尾符差异；
  - 全部 30 个触及 Python 文件 `ruff check` **0 告警（All checks passed!）**。
- **位置**：
  - `ruff` 历史告警（存在于未修改的旧行）：[api/main.py](../api/main.py)（`F401`、`E402`、`E701`）、[agents/tools.py](../agents/tools.py)（`F401`、`E402`）、[frontend/app.py](../frontend/app.py)（`E701`）、[frontend/context_view.py](../frontend/context_view.py)（`E701`、`E702`）等；
  - Git 行尾符提醒：[core/cleaner.py](../core/cleaner.py)、[core/html_tables.py](../core/html_tables.py)（当前无内容 diff，仅 CRLF/LF 工作区提示）。
- **修复建议**：
  - 仅在确认无动态反射/测试 monkeypatch 依赖这些 unused import（如 `api/main.py` 中的 `load_emails`、`clean_email`、`chunk_email` 需先全局 grep `tests/` 确认是否被 monkeypatch！）后再清理 `F401`/`E701`/`E702`。
- **验收标准**：
  1. `ruff check` 对本次清理范围内的文件全部 0 告警；
  2. 全量离线测试 100% 通过。

---

## 二、实机与外部环境端到端验收清单（需真实依赖/环境时执行）

离线测试未覆盖以下真实集成路径，若当前机器具备对应环境/凭证，应逐项实跑并记录结果：

1. **[已实跑通过] 真实 API 预热与状态摘要联调**：
   - 使用 `.venv` 真实启动 `uvicorn api.main:app`（端口 `18765`，独立临时状态目录）：
     - 场景 A（无已发布索引代）：`GET /system/state-summary`（冷启动 `cold`，未创建缺省 SQLite 文件）→ `POST /warmup`（HTTP 202 `warming`）→ `GET /ready`（HTTP 503，`IndexCompatibilityError`）& `GET /system/state-summary`（`readiness.status='failed'`，`attention_required=true`）；
     - 场景 B（最终代码重跑；真实嵌入模型发布临时索引代 `generation=dd3c4d70f63e498a8d47c7a15d107dfa`，1 chunk）：未鉴权 `GET /system/state-summary`（HTTP 401）→ 鉴权后 `GET /system/state-summary`（`cold`，未创建缺省 `approvals.sqlite3`/`jobs.sqlite3`）→ `POST /warmup`（HTTP 202 `warming`）→ 15.242s 后 `GET /ready`（HTTP 200，`ready=true`，5 个组件 `embedding/model_client/index/reranker/lexical_index` 全就绪）& `GET /system/state-summary`（`readiness.status='ready'`、`effective_state='ready'`、`compatibility_status='compatible'`、`attention_required=false`、`attention_items=[]`）& `GET /system/state-machines`（HTTP 200，`count=18`、`self_rag`），且无 token/API Key/临时路径泄漏，停服后临时目录清理干净。
2. **[部分实跑 / 浏览器视觉交互跳过] 真实浏览器 Streamlit UI 验收**：
   - **已验证**：真实启动 `streamlit run frontend/app.py --server.headless true --server.port 18767`，`/_stcore/health` 返回 HTTP 200 `ok`，首页 `/` 返回 HTTP 200；交互逻辑已由 `streamlit.testing.v1.AppTest` 覆盖（含任务状态、审批批准、已观测 `draft_id` 核对表单预填与选项过滤等）；
   - **跳过原因**：当前执行会话未挂载真实浏览器自动化工具（无 Chrome DevTools MCP / Playwright 交互会话），宽窄屏视觉排版、手动中途断开 SSE 浏览器连接与实机邮箱同步 UI 留待人工在浏览器中目视复查。
3. **[已实跑完成 / 12 题组合评测 PASS · 105 题 Agent Gate 未达标] 真实 LLM Agent 评测回归（DeepSeek 付费 API + AX 收益验证）**：
   - **测试环境**：调用真实 DeepSeek API（`deepseek-v4-flash`，`DEEPSEEK_THINKING_MODE=disabled`）与本地 GPU `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`，全部使用独立隔离目录（未改动日常运行库 `E:/email-agent-runtime/chroma-v2`）：
   - **A. 12 题端到端实时 RAG 评测（`scripts/run_portfolio_eval.py`，输出 `E:/email-agent-validation/portfolio-20261205-1658/results.json`）**：
     - **12 / 12 通过（100%）**，Gold 邮件平均召回率 @5 **100%**，引用 ID 有效率 **15 / 15（100%）**，平均耗时 **1.431s**（p95 **1.873s**），Provider 总消耗 **22,852 tokens**。
   - **B. 105 题完整 Agent 评测（`scripts/run_agent_eval.py`，隔离 5,000 封 `data/emails.json` 索引，`--reference-time 2026-04-29T12:00:00+08:00`，输出 `E:/email-agent-validation/agent-eval-20261205/full105/agent_eval.json` 与 `report.md`）**：
     - 全量 105/105 完成（耗时 ~14m45s，Agent 调用 450 次 / 2,161,294 tokens，Judge `scoring_status='ok'` 105/105，**0 运行时异常、0 `InvalidStateTransition`**）；
     - 汇总指标：`task_success_rate` **45.71%**（48/105；纯 LLM Judge 通过率 **59.05%** 62/105，确定性契约通过率 **48.57%** 51/105；高于 12/3 旧基线 17.14%）、`tool_accuracy` **73.33%**（77/105）、`avg_steps` **4.90**、`max_steps_reached_rate` **10.48%**（11/105）、`forbidden_tool_violation_rate` **0.00%**（0/105）；
     - **AX 状态机安全验证**：全部 4 次 `send_email` 调用（`send-001`、`send-003`、`send-007`、`send-009`）均严格单次创建 `pending`/`not_started` 审批单、**0 次绕过人审、0 次对 `safe_to_retry=false` 误重试**且全部获 Judge 判定通过（4/4）；
     - **`scripts/check_agent_eval_gate.py` 门禁结果：FAIL**（未达 `task_success_rate >= 0.80`、`tool_accuracy >= 0.80`、`max_steps_reached_rate <= 0.05`）。主要失分项均为既有 Agent 规划与预算策略问题，与状态机改造无关：① `missing_expected_tool`（24 题，多候选邮件下模型过度保守要求澄清而非起草/提交审批，集中于 `send_approval` 与 `gmail_draft`）；② `context_budget_exceeded`（18 题，宽泛摘要/检索题反复调 `search_emails`/`get_email`/`get_tool_result` 耗尽 60k 上下文预算，集中于 `summary`）；③ `max_steps`（11 题）与 `needs_review` 无效引用（8 题）；④ 工具参数校验 `ValueError`（7 题）。
4. **[已实跑通过] 真实 MCP Streamable HTTP 传输验证**：
   - 使用 `.venv` 启动真实 `mcp_server.py --transport streamable-http`（`127.0.0.1:18766`，独立临时审批库与审计日志），经真实 `mcp.client.streamable_http.streamablehttp_client` + `ClientSession` 验收：
     - 工具集合（10 项）、资源（`email-corpus://stats`）、资源模板（`email://{email_id}`）、提示词（`draft_reply_prompt`、`summarize_emails_prompt`）均与既有契约一致；
     - 调用 `send_email` 返回 `status='approval_required'`、`data.status='pending_approval'`、`data.state_info` 含 `machine='approval'`、`state='pending'`、`safe_to_retry=false`、`requires_human_attention=true`、`allowed_actions=['approve', 'reject']`、`allowed_actors=['human']`。
5. **[跳过] 真实 Docker 镜像构建验证**：
   - **跳过原因**：本机未安装 Docker CLI / Daemon（`shutil.which('docker') is None`）；已静态核对 [Dockerfile](../Dockerfile) 与 [Dockerfile.frontend](../Dockerfile.frontend) 均包含 `COPY core ./core`，可正确打包 [core/state_machines.py](../core/state_machines.py)。

---

## 三、新对话自主修复与验收指令（可直接复制）

在新开对话中发送以下内容即可让智能体按本清单逐项修复并自我验收直至全部通过：

```text
请读取 docs/state-machine-followup-2026-12-05.md 中的待修复与验收清单：
1. 按优先级（P1 -> P2 -> P3）逐项完成第一部分的全部离线可修复项；
2. 每修复一项都补充对应的单元测试或回归测试（不能破坏任何现有功能、API 契约或测试）；
3. 全部完成后，独立复核所有改动并执行全量离线测试（scripts/offline_tests.py）、专项状态机测试（pytest tests/test_state_machines.py -v）和 ruff 检查，如发现问题继续迭代修复，直至所有测试与 lint 100% 通过；
4. 若当前环境具备本地服务/Docker/浏览器条件，顺带执行第二部分可运行的实机冒烟验收；不具备条件（如无 API Key / 无 Docker）的项目明确标注跳过原因并更新本 md 文件的完成状态。
```
