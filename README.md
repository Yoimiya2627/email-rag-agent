# Email RAG Agent

本地优先的邮箱检索问答与可控动作 Agent：基于混合检索（`bge-m3` 向量 + SQLite FTS5/BM25 + RRF + 可选 Cross-Encoder 重排）、Function-Calling 工具循环、SQLite WAL 持久化 LangGraph 人机审批（HITL）以及独立 FastMCP 工具服务，覆盖邮件检索、原文分页回读、批量摘要、统计聚合、草稿起草与人工审批执行。

> **架构与安全边界**：当前版本为**单主单节点架构**（`uvicorn --workers 1` + SQLite WAL + 嵌入式 ChromaDB），`API_AUTH_TOKEN` 仅对应单一可信 owner，Windows 163 IMAP 授权码使用本机 DPAPI 加密。高风险发送动作默认 `MAIL_PROVIDER=simulated`；切换 `gmail` 也仅创建草稿，不默认真实发信。个人单机 / 本机 Docker Compose 部署见 [个人单机部署](docs/personal-deployment.md)；多租户、PostgreSQL / Qdrant / Redis 集群及离线内网 vLLM（Qwen3-32B）方案见 [企业多租户与高并发部署方案](docs/enterprise-deployment.md)。

[快速开始](#快速开始) · [105 题评测结果](#105-题端到端评测结果2026-12-19) · [延迟与评测边界](#延迟质量与评测边界) · [核心工程能力](#核心工程能力) · [系统架构](#系统架构) · [配置说明](#配置说明) · [MCP Server](#mcp-server) · [API 端点](#api-端点) · [延伸文档](#延伸文档)

---

## 105 题端到端评测结果（2026-12-19）

仓库通过 `agents/eval_contract.py` 与 `scripts/check_agent_eval_gate.py` 对核心 `.py` 代码与 105 题原卷 `data/agent_testset.json` 做 LF 归一化 SHA-256 校验，并从逐题记录重算全部指标。以下为冻结提交 `44c8c2f` 在 5,000 封合成邮件语料上实跑的端到端结果，原始脱敏数据见 [data/eval_results/agent_eval.json](data/eval_results/agent_eval.json)。

- **定位声明**：`84/105`（`80.00%`）压在 `80.00%` 门禁线上，`n=105` 单次运行 `95%` 置信区间约 `±7.7 pp`（Wilson `[71.4%, 86.5%]`），且为同模型自评（`deepseek-v4-flash`）+ 合成语料；**该套件定位为防回退工程门禁（Regression Gate），而非通用效果证明**。
- **检索耗时速览**：开启 Cross-Encoder 重排（`rerank_limit <= 30`、CUDA）下，`search_emails` 实测检索关键路径 **`p50 0.47s / p95 0.67s`**（稳态 `max 0.76s`，首题模型冷加载 `22.03s`，按 `agent_eval.json` 中 `max(embed_ms, fts_ms) + rerank_ms` 实算）；该耗时仅覆盖单次检索阶段，不含多步 LLM 规划等待。

| 指标 | 门禁阈值 | 2026-12-19 冻结实跑（`44c8c2f`） | 门禁状态 |
|---|---|---|---|
| 评测任务数 (`n_tasks`) | `>= 100` | **`105`**（`105/105` 完成） | **PASS** |
| 评分成功率 (`scoring_status=ok`) | — | **`105/105`**（`0` 报错；`judge_input_chars` 最大 `23,957 <= 24,000`） | **PASS** |
| 综合任务通过率 (`task_success_rate`) | `>= 80.00%` | **`80.00%`**（`84/105`） | **PASS** |
| LLM Judge 语义通过率 (`judge_success`) | 参考项 | **`90.48%`**（`95/105`） | — |
| 工具调用覆盖准确率 (`tool_accuracy`) | `>= 80.00%` | **`88.57%`**（`93/105`） | **PASS** |
| 禁用工具违规率 (`forbidden_tool_violation_rate`) | `<= 0.00%` | **`0.00%`**（`0/105`） | **PASS** |
| 超步上限率 (`max_steps_reached_rate`) | `<= 5.00%` | **`3.81%`**（`4/105`） | **PASS** |
| 平均工具步数 (`avg_steps`) | 参考项 | **`3.80`** | — |
| 失败归因分布 (`failure_category`) | 明细项 | `success=84`、`missing_expected_tool=12`、`max_steps=4`、`task_failed=2`、`tool_error=2`、`execution_contract_failed=1` | — |

### `search_emails` 检索阶段耗时实测（5,000 封索引，开启 Cross-Encoder 重排）

本轮 `search_emails` 共调用 `209` 次，其中 `207` 次进入检索并记录 `search_metrics`（另有 `2` 次在检索前因参数校验返回错误：`search-008` `search_cursor_invalid`、`search-016` `invalid_date_hint`）。`core/retriever.py` 并发执行向量检索（`embed_ms`）与 SQLite FTS5（`fts_ms`），随后执行 Cross-Encoder 重排（`rerank_ms`，硬上限 `rerank_limit <= 30`）；下表按 `agent_eval.json` 中 `max(embed_ms, fts_ms) + rerank_ms` 实算单次检索关键路径（`p50` 取中位数，`p95` 取 nearest-rank）：

| 统计口径（`agent_eval.json`） | 样本数 | `avg` | `p50` | `p95` | `max` | 说明 |
|---|---:|---:|---:|---:|---:|---|
| 检索关键路径（全量） | 207 | **`558.7 ms`** | **`472.6 ms`** | **`672.1 ms`** | `22,031.1 ms` | 含首题 `search-001` 冷加载 `22.03s`（`embed_ms=16,103.9` + `rerank_ms=5,927.1`） |
| 检索关键路径（稳态） | 206 | **`454.4 ms`** | **`470.8 ms`** | **`664.0 ms`** | **`763.7 ms`** | 剔除首题冷加载后，单次检索关键路径最大 `0.76s` |

### 延迟、质量与评测边界

- **单次检索耗时 vs. 整轮端到端等待**：上表仅衡量 `search_emails` 单次检索关键路径，不含外层工具封装与多步 LLM 规划的整轮端到端等待时间。本轮 `avg_steps=3.80`、`max_steps_reached=4/105`（`3.81%`），按 `records[].model_usage.calls[].duration_ms` 实算（105 题共 `480` 次 LLM 调用，均值 `4.57` 次/题），单题累计 LLM 等待为 **`avg 5.59s / p50 5.42s / p95 11.91s / max 22.00s`**，多步规划与多次 LLM 往返仍是整轮等待的主要来源。
- **冷启动与默认运行模式取舍**：上述稳态检索（`max 0.76s`）在 CUDA（`rerank_device`: `cuda=198`、`cache=5`、`none=4`）下测得；首题模型冷加载耗时 `22.03s`，5,000 封本地索引重建在 `active_index_manifest.checkpoint_metrics` 的 `verify` 检查点累计 `99.21s`（`model_load=40.68s`、`embedding=42.96s`、`write=11.59s`）。默认 `.env` 关闭重排与查询改写（`ENABLE_RERANKER=false`、`ENABLE_QUERY_REWRITE=false`，即 V2 混检路径），在 CPU 或低延迟优先环境下不强加本地重排开销。
- **确定性契约与语义通过率的差值**：本轮 `judge_success` 为 `90.48%`（`95/105`），而综合 `task_success_rate` 为 `80.00%`（`84/105`）。差值 `11` 题回答已获语义认可，但因未满足确定性执行契约被门控判否（`missing_expected_tool=5`、`max_steps=3`、`tool_error=2`、`execution_contract_failed=1`；105 题原卷未修改）。
- **Judge 模型与语料边界**：本轮 Agent 规划/回答模型与 `llm_binary_v2` 裁判模型均调用 `deepseek-v4-flash`（见 `agent_eval.json` 中 `provenance.model` 与 `provenance.config.AGENT_PLANNER_MODEL`），属于同模型自评，存在同源打分偏好风险，且云端别名未锁定权重快照（`cloud_model_revision.status=unavailable`）。同时 `data/emails.json` 为 5,000 封合成邮件，不能直接等同真实生产邮箱分布。
- **历史 30 题消融不替代主门禁**：早期 `n=30` 合成子集消融（2026-11-02 配对验收 V2 `66.67%` → V7 `86.67%`，见 [docs/validation/2026-11-02/release-acceptance.md](docs/validation/2026-11-02/release-acceptance.md)；更早 V1–V7 `61.67%` → `80.00%` 见 [docs/evaluation.md](docs/evaluation.md)）仅反映小样本单步检索召回方向，不含多步工具与审批契约。
- **离线门禁与分层回归**：`scripts/check_agent_eval_gate.py --input data/eval_results/agent_eval.json` 返回 `PASS (rc=0)`，`--freshness-only` 返回 `mismatches: []`。本地全量离线回归（`sys.addaudithook` 阻断 `socket.connect`、源码写盘与凭据读取，含前端）记录为 **`2,467 passed, 3 skipped, 190 subtests passed, 0 failed`**（`tests/test_approval_graph.py` 为 **`28 passed, 0 skipped`**）；GitHub Actions CI（`.github/workflows/tests.yml`）按 `core` + `storage` 分层执行（缺 `streamlit` 时跳过前端用例，并在 `storage` 作业中强制 `tests/test_approval_graph.py` 0 skipped）。

<details>
<summary>展开查看：冻结 SHA-256 指纹、生效环境变量与分阶段耗时明细（完整存档见 docs/evaluation.md）</summary>

- **SHA-256 指纹与契约**：冻结提交 `44c8c2f`；`source_sha256: d7be7372593b7b9f73376d17d00682d7e5e8f69221e06f65244bf96f2c620d67`；`dataset_sha256: 0e3fac60ae81b5e6383e22a352ef419d5b484710f9da3d0e33815dd7f67d95b6`；`fingerprint_format: text-lf-v1`；`evaluation_contract_version: 4`。
- **语料与索引构建**：`data/emails.json`（`5,000` 封，日期 `2026-01-01` 至 `2026-04-28`，`5,001` 个片段）；索引生成代号 `b2d26408f8ee4352b20fd5d22aad0551`，`checkpoint_metrics` 记录 `verify` 检查点累计 `99.21s`（`model_load=40.68s`、`embedding=42.96s`、`write=11.59s`）；参考时间 `--reference-time 2026-04-29T12:00:00+08:00`（`evaluation_time_mode=time`）。
- **生效核心配置开关**：
  - 模型与评判：`DEEPSEEK_MODEL=deepseek-v4-flash`、`AGENT_PLANNER_MODEL=deepseek-v4-flash`（Agent 与 Judge 同源）、`DEEPSEEK_THINKING_MODE=disabled`、`LLM_VLLM_DISABLE_THINKING=false`、`LLM_TIMEOUT=60`、`LLM_MAX_RETRIES=2`、`EVAL_JUDGE_TIMEOUT_SECONDS=30.0`、`EVAL_JUDGE_CONTEXT_CHAR_LIMIT=24000`。
  - 检索与重排：`EMBEDDING_MODEL=BAAI/bge-m3`（`revision=5617a9f61b028005a4858fdac845db406aefb181`）、`CROSS_ENCODER_MODEL=BAAI/bge-reranker-v2-m3`、`EMBEDDING_DEVICE=auto`、`CROSS_ENCODER_DEVICE=auto`、`RERANKER_BACKEND=cross_encoder`、`ENABLE_BM25=true`、`ENABLE_RRF=true`、`ENABLE_RERANKER=true`、`ENABLE_QUERY_REWRITE=true`、`ENABLE_UNIFIED_QUERY_PLANNER=true`、`ENABLE_FUSED_REWRITE_FILTER=true`、`TOP_K=5`、`RERANK_TOP_N=3`。
  - Agent 预算与压缩：`AGENT_MAX_STEPS=8`、`AGENT_MAX_TOOL_CALLS=12`、`AGENT_RUN_TIMEOUT=120.0`、`AGENT_CONTEXT_CHAR_LIMIT=60000`、`AGENT_TOOL_OUTPUT_LIMIT=8000`、`AGENT_MAX_TOKENS=4000`、`AGENT_MAX_REPEAT=2`、`CONTEXT_TOOL_COMPACTION_PRESSURE=0.6`、`AGENT_TOOL_BACKEND=local`、`MAIL_PROVIDER=simulated`。
- **检索阶段耗时与硬件分布（`n=207` 有埋点调用，括号内为剔除首题冷加载后的 `n=206` 稳态）**：
  - `embed_ms`：`avg=275.5 ms / p50=215.4 ms / p95=307.8 ms / max=16,103.9 ms`（稳态 `avg=198.7 ms / p50=214.6 ms / p95=305.6 ms / max=416.5 ms`）
  - `fts_ms`：`avg=27.1 ms / p50=18.7 ms / p95=39.9 ms / max=1,481.4 ms`（稳态 `avg=20.0 ms / p50=18.7 ms / p95=39.4 ms / max=61.6 ms`）
  - `rerank_ms`：`avg=283.1 ms / p50=244.7 ms / p95=435.1 ms / max=5,927.1 ms`（稳态 `avg=255.7 ms / p50=244.4 ms / p95=434.3 ms / max=563.3 ms`）
  - `rerank_pairs`：`p50=20 / p95=30 / max=30`；`rerank_device`：`cuda=198`、`cache=5`、`none=4`。
- **评分输入与失败归因分布**：`scoring_status=ok` 为 `105/105`（`judge_input_chars` 范围 `451–23,957`，中位数 `8,035`，最大值位于 `gmail-002`）；`failure_category` 为 `success=84`、`missing_expected_tool=12`、`max_steps=4`、`task_failed=2`、`tool_error=2`、`execution_contract_failed=1`。完整明细见 [docs/evaluation.md#0-冻结版本-105-题端到端评测明细2026-12-19](docs/evaluation.md#0-冻结版本-105-题端到端评测明细2026-12-19)。

</details>

---

## 快速开始

### Windows PowerShell

> Windows 下 ChromaDB 持久化目录的完整解析路径必须仅含 ASCII 字符。若仓库位于中文路径下，请在 `.env` 中将 `CHROMA_PERSIST_DIR` 指向纯 ASCII 目录（例如 `<ASCII_RUNTIME_DIR>/chroma_db`）。

```powershell
copy .env.example .env
# 编辑 .env，填写 DEEPSEEK_API_KEY（或通用 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL）
python -m venv .venv
.\tasks.ps1 install
# 可选：显式预下载本地嵌入模型权重
.\tasks.ps1 preload
.\tasks.ps1 index
.\tasks.ps1 run
```

若 PowerShell 拦截脚本策略：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### macOS / Linux

```bash
cp .env.example .env
# 编辑 .env，填写 DEEPSEEK_API_KEY（或通用 LLM_* 变量）
python3 -m venv .venv
make install
make preload
make index
make run
```

默认访问地址（仅监听本机回环）：

- Frontend: `http://localhost:8501`
- FastAPI docs: `http://localhost:8000/docs`
- MCP server: `http://127.0.0.1:8001/mcp`

---

## 核心工程能力

### 1. 上下文管理、检索限流与安全边界
- **压力门控上下文压缩（`core/tool_compaction.py` + `core/tool_results.py`）**：达到 `CONTEXT_TOOL_COMPACTION_PRESSURE=0.60` 阈值后压缩历史工具输出，保留 `45–60` 字关键摘要并将原始载荷落盘至 `ToolResultStore` 供 `get_tool_result` 按需回读；评测侧 `judge_material()` 按引文优先级执行 `24,000` 字符结构化裁剪，消除裁判输入超限报错。
- **检索限流与阶段埋点（`agents/tools.py` + `core/retriever.py` + `core/reranker.py`）**：`search_emails` 硬限制 `rerank_limit <= 30`、引导默认 `limit <= 5`，按任务隔离 `SEARCH_PAGES` 分页缓存，并在检索埋点（`agent_eval.json` / `trace.jsonl`）中记录不含正文的阶段耗时（`embed_ms`、`fts_ms`、`rerank_ms`、`rerank_pairs`、`rerank_device`）；索引清单使用 LF 归一化哈希（`core/index_manifest.py`）避免 Windows CRLF 换行引发配置指纹漂移。
- **CWE-22 统一 409 路径沙箱（`core/storage_paths.py`）**：`resolve_index_data_path()` 在 `Path.resolve()` 与文件系统 `stat()` 之前拦截 UNC/Win32 设备路径、盘符相对路径、NTFS ADS、保留设备名与控制字符，拒绝指向内部 SQLite / 审计日志 / 凭据 / Chroma 目录的输入，对外返回脱敏 HTTP 409。
- **SQLite `BEGIN IMMEDIATE` 审批幂等与人工对账（`agents/approvals.py`）**：原子抢占审批状态并校验 `payload_hash`；外部执行超时或结果不明时落盘 `unknown`/`executing` 并禁止自动重试，须由人工核实后经 `POST /agent/approvals/{id}/reconcile` 结案。
- **零外网离线回归测试（`scripts/offline_tests.py`）**：隔离状态目录、禁用 dotenv，通过 `sys.addaudithook` 拦截外网 `socket.connect`、工作区写盘与 `.env`/凭据读取；支持本地全量离线回归（`2,467 passed / 0 failed`，含前端）与 GitHub Actions `core` / `storage` 分层 CI（缺 `streamlit` 时跳过前端用例，并在 `storage` 作业中强制 `test_approval_graph.py` 0 skipped）。

### 2. 持久化 LangGraph HITL 与 SSE 断点续跑
- **5 节点拓扑（`agents/approval_graph.py`）**：`plan → exec_safe_tools → plan`、`plan → prepare_approval → human_review (interrupt/resume) → finalize → END` 与 `plan → finalize → END`。
- **`SqliteSaver` WAL 持久化与 `interrupt()` 首行约束**：检查点启用 WAL 与 `busy_timeout=30000ms`；`node_human_review` 首条语句强制为 `interrupt(...)`（由 AST 单测校验），防止恢复重放节点时重复触发副作用。
- **跨进程重启恢复与幂等重放（`api/graph_routes.py`）**：
  - `POST /chat/graph/agent/stream`：SSE 流式输出 `token` / `tool_start` / `tool_end` / `approval_required` / `error` / `done`，使用 HTTP/2 合规响应头（`Cache-Control: no-cache`、`X-Accel-Buffering: no`，不发送 `Connection: keep-alive`），异常或取消时兜底输出脱敏终态 `error` + `done` 帧；
  - `POST /chat/graph/agent/resume`：进程被 `SIGKILL` 或重启后可从同一 WAL 检查点恢复审批执行；重复提交相同决策返回 `idempotent_replay=true` 且外部执行器调用 `0` 次，冲突决策返回 `409`；引用计数延迟关闭确保 Windows 文件句柄干净释放。

### 3. FastMCP 工具服务与 OpenAI 兼容模型接入
- **非阻塞并发与跨重试幂等（`mcp_server.py` + `agents/mcp_adapter.py`）**：使用 `_offload_sync`（`anyio.to_thread.run_sync` 保留 `ContextVar`）卸载同步阻塞调用；跨重试传递基于 `operation_key` 与参数摘要生成的确定性 `_meta` 幂等键（不含单次 `run_id`）绑定 `ExecutionScope`；预提交/参数校验失败保持 `error` 语义，不误报为 `unknown`。
- **传输与访问控制**：`MCP_PUBLIC_URL` 禁止向客户端暴露 `0.0.0.0`/`::` 地址；支持 `TransportSecuritySettings` DNS 重绑定防护、可选 `StaticBearerTokenVerifier`、`MCP_ALLOWED_TOOLS` 白名单、`MCP_READ_ONLY_MODE` 只读开关与结构化审计 JSONL。
- **OpenAI 兼容与 vLLM / Qwen3 适配（`core/model_clients.py` + `core/model_outcomes.py`）**：支持通用 `LLM_*` 配置（回退兼容 `DEEPSEEK_*`）、HTTP/1.1 Keep-Alive SSE 连接复用、OpenAI SDK `max_retries=0` 下的应用层 `429/502/503/504` 有界指数退避（受 `deadline` 与 `cancel_event` 约束）、面向 vLLM/SGLang 的显式开关 `LLM_VLLM_DISABLE_THINKING`（注入 `chat_template_kwargs.enable_thinking=false`）以及非流式/流式 `<think>` 标签剥离。

---

## 系统架构

```text
Streamlit UI (127.0.0.1:8501)
   |
FastAPI (127.0.0.1:8000, --workers 1)
   |-- /chat                    -> Coordinator -> Specialist Agents -> core.pipeline.retrieve()
   |-- /chat/stream             -> Coordinator -> worker thread -> bounded queue.Queue -> SSE
   |-- /chat/graph              -> LangGraph Self-RAG (retrieve / grade / rewrite / generate)
   |-- /chat/agent              -> Function-calling ReAct loop -> local / MCP tool backend
   |-- /chat/graph/agent/stream -> Persistent LangGraph HITL (SqliteSaver WAL) -> SSE
   |-- /chat/graph/agent/resume -> Cross-restart interrupt() resume + idempotent replay
   |-- /agent/approvals/*       -> SQLite BEGIN IMMEDIATE approve / reject / reconcile
   |-- /agent/mcp-audit         -> Query structured MCP audit JSONL
   |
Core RAG & Storage
   |-- Query rewrite & filter extraction (optional fused planner)
   |-- Hybrid search: bge-m3 vector (ChromaDB) + SQLite FTS5/BM25 -> RRF fusion
   |-- Optional Cross-Encoder reranker (bge-reranker-v2-m3, rerank_limit <= 30)
   |-- Unified LLM client (DeepSeek / OpenAI-compatible / vLLM Qwen3)
```

---

## 配置说明

完整配置见 [`.env.example`](.env.example)。`LLM_*` 优先于 `DEEPSEEK_*`；Docker、反向代理或远程访问须配置高强度随机 `API_AUTH_TOKEN`。

| 配置 | 默认值 | 说明 |
|---|---|---|
| `LLM_API_KEY` / `DEEPSEEK_API_KEY` | 空 | OpenAI 兼容或 DeepSeek API 密钥 |
| `LLM_BASE_URL` / `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | 远端或本地 vLLM OpenAI 兼容端点 |
| `LLM_MODEL` / `DEEPSEEK_MODEL` | `deepseek-v4-flash` | 主生成与默认规划模型 |
| `DEEPSEEK_THINKING_MODE` | `disabled` | 仅作用于官方 DeepSeek V4 模型客户端（`enabled` / `disabled`） |
| `LLM_VLLM_DISABLE_THINKING` | `false` | 显式开关：为 vLLM/SGLang 端点注入 `chat_template_kwargs.enable_thinking=false` |
| `LLM_MAX_RETRIES` | `2` | 应用层对瞬时 `429/502/503/504` 的有界指数退避重试次数（SDK `max_retries=0`） |
| `EMBEDDING_MODEL` / `EMBEDDING_DEVICE` | `BAAI/bge-m3` / `cpu` | 嵌入模型与设备（有 CUDA 可设 `auto`） |
| `CROSS_ENCODER_MODEL` / `CROSS_ENCODER_DEVICE` | `BAAI/bge-reranker-v2-m3` / 随嵌入 | Cross-Encoder 重排模型与设备（有 CUDA 可设 `auto`） |
| `ENABLE_BM25` / `ENABLE_RRF` | `true` / `true` | 混合检索与 RRF 融合 |
| `ENABLE_RERANKER` / `ENABLE_QUERY_REWRITE` | `false` / `false` | 默认 V2 低延迟配置；本次 105 题实跑均设为 `true` |
| `AGENT_MAX_STEPS` / `AGENT_MAX_TOOL_CALLS` | `8` / `12` | 单次 Agent 规划步数与总工具调用上限 |
| `AGENT_TOOL_OUTPUT_LIMIT` / `AGENT_CONTEXT_CHAR_LIMIT` | `8000` / `60000` | 单次工具输出截断与 Agent 总上下文字符上限 |
| `CONTEXT_TOOL_COMPACTION_PRESSURE` | `0.60` | 工具结果压缩触发水位（占上下文预算比例） |
| `GRAPH_CHECKPOINT_PATH` | `./data/sessions/graph_checkpoints.sqlite3` | LangGraph HITL `SqliteSaver` WAL 检查点路径 |
| `APPROVAL_STORE_PATH` | `./data/approvals/pending_actions.json` | 审批存储（SQLite 持久化，兼容旧 JSON 只读迁移） |
| `MAIL_PROVIDER` | `simulated` | 审批执行器：`simulated` 或 `gmail`（draft-only，不发送） |
| `AGENT_TOOL_BACKEND` | `local` | `local` 进程内工具或 `mcp` Streamable HTTP MCP 后端 |
| `MCP_PUBLIC_URL` / `MCP_ALLOWED_HOSTS` | 空 | 容器/反代部署 MCP 时的可达公网 URL 与 DNS 重绑定白名单 |

---

## Agent 工具层与持久化 HITL

| Tool | 风险级别 | 人工审批 | 能力说明 |
|---|---|---:|---|
| `search_emails` | low | 否 | 混合检索邮件（支持发件人/日期/标签过滤，`rerank_limit <= 30`） |
| `get_email` | low | 否 | 按 `email_id` 分页回读邮件正文，保留来源版本与可见范围 |
| `get_thread` | low | 否 | 分页查看同一邮件线程成员与上下文 |
| `summarize_emails` | low | 否 | 检索并生成多封邮件结构化摘要 |
| `email_stats` | low | 否 | 发件人 Top、标签分布与每日邮件量聚合统计 |
| `draft_reply` | medium | 否 | 生成可编辑回复草稿，不触发外部发送 |
| `send_email` | high | **是** | 仅创建 `pending_approval` 审批单；经人工批准后按 `MAIL_PROVIDER` 执行 |

高风险审批提供两条路径：
- **REST 审批单模式**（`/chat/agent` + `/agent/approvals/{id}/approve|reject|reconcile`）；
- **持久化 LangGraph HITL 模式**（`/chat/graph/agent/stream` 触发 `approval_required` 中断并将状态写入 WAL 检查点，进程重启后仍可通过 `POST /chat/graph/agent/resume` 携带 `decision: approve|reject` 幂等恢复）。

---

## MCP Server

启动独立 Streamable HTTP MCP Server：

```powershell
.\.venv\Scripts\python.exe mcp_server.py --transport streamable-http
```

将 `/chat/agent` 切换至 MCP 后端：

```env
AGENT_TOOL_BACKEND=mcp
MCP_SERVER_URL=http://127.0.0.1:8001/mcp
MCP_AUTH_TOKEN=<shared-secret>
```

暴露能力包括与 `agents/tool_registry.py` 同源的 Tools、Resources（`email://{email_id}`、`email-corpus://stats`）及 Prompts（`draft_reply_prompt`、`summarize_emails_prompt`），内置 `anyio.to_thread.run_sync` 非阻塞卸载、确定性 `_meta` 幂等键、DNS 重绑定防护、白名单/只读策略与审计查询（`GET /agent/mcp-audit`）。

---

## Gmail 只读同步与 163 本地同步

- **Gmail 只读同步**：使用与草稿权限隔离的 `gmail.readonly` scope，输出至 `.gitignore` 忽略的 `data/real_emails/` 与 `data/mail_sync/`：
  ```powershell
  .\.venv\Scripts\python.exe scripts\sync_gmail_readonly.py --index
  ```
- **Windows 163 邮箱同步与自动索引**：在 `.env` 中启用 `MAIL_AI_INDEX_ENABLED=true`（及可选 `MAIL_SCHEDULER_ENABLED=true`），同步后的已验证正文将自动发布新索引代并保留来源与覆盖度元数据；163 授权码由本机 Windows DPAPI 加密保护（不可直接挂载至 Linux 容器解密）。

---

## 离线回归与评测复现

### 1. 离线零外网回归测试

> 本地完整环境（含 `streamlit`）可运行全量离线回归（`2,467 passed / 0 failed`）；GitHub Actions CI 按 `core` + `storage` 分层执行，缺 `streamlit` 时跳过前端用例，并在 `storage` 作业强制 `tests/test_approval_graph.py` 0 skipped。

```powershell
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe -B scripts\offline_tests.py tests\ -q
# LangGraph HITL 专项 0-skipped 门禁
.\.venv\Scripts\python.exe -B scripts\offline_tests.py tests\test_approval_graph.py -v
```

### 2. 重建 5,000 封本地索引

```powershell
.\.venv\Scripts\python.exe -B scripts\index_emails.py --clear --force-reembed --json-report -
```

### 3. 复现 105 题评测与离线门禁校验

```powershell
.\.venv\Scripts\python.exe -B scripts\run_agent_eval.py `
  --reference-time 2026-04-29T12:00:00+08:00 `
  --run-dir <ASCII_EVAL_DIR>/phase3-freeze-105 `
  --output <ASCII_EVAL_DIR>/phase3-freeze-105/agent_eval.json `
  --report-output <ASCII_EVAL_DIR>/phase3-freeze-105/report.md `
  --trace-input <ASCII_EVAL_DIR>/phase3-freeze-105/trace.jsonl

.\.venv\Scripts\python.exe -B scripts\check_agent_eval_gate.py `
  --input data/eval_results/agent_eval.json
```

---

## API 端点

| Method | Path | 说明 |
|---|---|---|
| `GET` | `/health` | 进程存活探测 |
| `GET` / `POST` | `/ready` / `/warmup` | 索引兼容与就绪检查 / 显式服务预热 |
| `POST` / `GET` | `/index`、`/index/clear`、`/index/status` | 沙箱化索引构建、清空与状态查询 |
| `POST` | `/chat`、`/chat/stream`、`/chat/graph` | Coordinator 路由、SSE 流式问答、LangGraph Self-RAG |
| `POST` | `/chat/agent` | Function-calling Agent（本地或 MCP 工具后端） |
| `POST` | `/chat/graph/agent/stream`、`/chat/graph/agent/resume` | 持久化 LangGraph HITL SSE 流与跨重启幂等续跑 |
| `GET` / `DELETE` | `/chat/history`、`/chat/sessions`、`/chat/facts`、`/chat/evidence` | 会话持久化、历史搜索、任务约束与引用范围 |
| `GET` / `POST` | `/evidence/email`、`/evidence/thread`、`/evidence/reread` | 来源版本校验与分页回读 |
| `POST` / `GET` | `/jobs/agent`、`/jobs/index`、`/jobs/{id}/cancel\|resume` | 有界后台任务与显式恢复 |
| `GET` / `POST` | `/agent/approvals`、`/agent/approvals/{id}/approve\|reject\|reconcile` | 审批单列表、人工批准/拒绝与未知态人工对账 |
| `GET` | `/agent/mcp-audit` | MCP 工具调用结构化审计日志查询 |
| `POST` | `/query` | 直接 RAG 检索问答 |

---

## 目录结构

```text
api/
  main.py                      FastAPI 主入口、审批与会话/任务路由
  graph_routes.py              LangGraph HITL SSE 流式与持久化 /resume 路由
  security.py / sessions.py    单主鉴权与 SQLite 会话持久层
agents/
  agent_loop.py                Function-calling ReAct 主循环与上下文压力压缩
  approval_graph.py            5 节点 LangGraph HITL 状态机与 SqliteSaver WAL 封装
  approvals.py                 SQLite BEGIN IMMEDIATE 审批状态机与人工对账
  tool_registry.py / tools.py  工具单一事实源、schema 校验与检索埋点
  mcp_adapter.py               Streamable HTTP MCP 客户端、幂等 _meta 与审计
  eval_contract.py / evalops.py SHA-256 评测契约与失败归因报告
  mail_providers.py            Simulated / Gmail draft-only 审批执行器
core/
  pipeline.py / retriever.py   混合检索（bge-m3 + FTS5/BM25 + RRF）主链路
  reranker.py                  Cross-Encoder / LLM 重排器与熔断降级
  model_clients.py             通用 LLM_* 封装、Keep-Alive 连接池、429/5xx 退避与 Qwen3 支持
  model_outcomes.py            流式/非流式 <think> 剥离与输出完整性校验
  storage_paths.py             CWE-22 索引路径沙箱与统一 409 防护
  tool_compaction.py           压力门控工具结果压缩与摘要保留
  index_manifest.py            LF 归一化索引代清单与原子切换
mcp_server.py                  独立 FastMCP 服务端（非阻塞卸载 + DNS 重绑定防护）
frontend/app.py                Streamlit 交互前端
scripts/                       索引重建、离线回归、105 题评测与门禁脚本
tests/                         2,467+ 项离线自动化测试套件
docs/                          个人部署、企业级方案、架构与评测存档文档
```

---

## 延伸文档

- **企业多租户、高并发与离线内网部署**：[docs/enterprise-deployment.md](docs/enterprise-deployment.md)（OIDC/JWT、租户命名空间 `thread_id`、向量 pre-filter、KMS/Vault、PostgreSQL/Qdrant/Redis 方案、2× A10/L40 + vLLM Qwen3-32B 注意事项与分布式审批 Lease/Fencing Token）。
- **个人单机与本机 Docker Compose**：[docs/personal-deployment.md](docs/personal-deployment.md)、[docs/state-retention-and-recovery.md](docs/state-retention-and-recovery.md)。
- **系统设计与评测存档**：[docs/architecture.md](docs/architecture.md)、[docs/evaluation.md](docs/evaluation.md)（105 题冻结明细与历史 V1–V7 30 题消融存档）。
