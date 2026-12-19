# Email RAG Agent

面向个人与团队邮箱检索、证据问答与可控动作执行的智能邮件 Agent：基于混合检索（`bge-m3` 向量 + SQLite FTS5/BM25 + RRF + 可选 Cross-Encoder 重排）、工具调用 ReAct 循环、持久化 LangGraph 人机审批工作流（HITL）以及可独立部署的 FastMCP 工具服务，实现从邮件检索、证据回读、批量摘要、回信草稿到人工审批落地的完整闭环。

> **架构定位与边界声明**：当前开源版本采用**单主单节点（Single-Owner / Single-Node）架构**（`uvicorn --workers 1` + 本地 SQLite WAL + 嵌入式 ChromaDB），`API_AUTH_TOKEN` 仅代表单一可信 owner，审批默认 `simulated`、`MAIL_PROVIDER=gmail` 仅创建草稿（不默认真实发送），Windows 163 IMAP 同步凭据使用本机 DPAPI。如需向企业多租户、PostgreSQL / Qdrant / Redis 高并发集群及离线内网 vLLM（Qwen3-32B）演进，请直接阅读 [**企业级私有化与高并发部署演进蓝图**](docs/enterprise-deployment.md)；个人单机与本机 Docker Compose 部署见 [个人单机部署](docs/personal-deployment.md)。

## 目录

- [权威评测成绩单（2026-12-19）](#权威评测成绩单2026-12-19)
- [核心工程能力](#核心工程能力)
- [系统架构](#系统架构)
- [快速开始](#快速开始)
- [配置说明](#配置说明)
- [Agent 工具层与持久化 HITL](#agent-工具层与持久化-hitl)
- [MCP Server](#mcp-server)
- [Gmail Read-only Sync 与 163 本地同步](#gmail-read-only-sync-与-163-本地同步)
- [Trace、Eval 与离线回归测试](#traceeval-与离线回归测试)
- [API 端点](#api-端点)
- [目录结构](#目录结构)
- [延伸文档与架构边界](#延伸文档与架构边界)

---

## 权威评测成绩单（2026-12-19）

仓库采用防篡改 EvalOps 契约（`agents/eval_contract.py` + `scripts/check_agent_eval_gate.py`），对全仓应用 `.py` 代码（`agents/`、`api/`、`config/`、`core/`、`models/`、`scripts/`、`mcp_server.py`）与 105 题原卷 `data/agent_testset.json` 分别计算 LF 归一化 SHA-256 指纹，并从逐题记录重算全部指标。**本节为当前仓库唯一权威端到端成绩单**，原始脱敏报告固化于 [data/eval_results/agent_eval.json](data/eval_results/agent_eval.json)。

### 冻结版本与评测口径

- **代码提交与指纹**：冻结提交 `44c8c2f`（`source_sha256: d7be7372593b7b9f73376d17d00682d7e5e8f69221e06f65244bf96f2c620d67`，`dataset_sha256: 0e3fac60ae81b5e6383e22a352ef419d5b484710f9da3d0e33815dd7f67d95b6`，`fingerprint_format: text-lf-v1`，`evaluation_contract_version: 4`；105 题原卷零修改）。
- **语料与索引**：`data/emails.json`（`5,000` 封合成邮件，日期覆盖 `2026-01-01` 至 `2026-04-28`，切分为 `5,001` 个片段）；使用冻结代码全量重建本地索引（Chroma + SQLite FTS5 sidecar + LF 归一化 manifest，生成代号 `b2d26408f8ee4352b20fd5d22aad0551`，CUDA FP16 总耗时 `100.56s`，其中向量编码 `42.96s`）。
- **参考时间**：`--reference-time 2026-04-29T12:00:00+08:00`（`evaluation_time_mode=time`，与 5,000 封语料时间边界及 12 月 6 日历史对照基线一致）。
- **生效核心配置开关**：
  - 模型与思维链：`DEEPSEEK_MODEL=deepseek-v4-flash`、`AGENT_PLANNER_MODEL=deepseek-v4-flash`、`DEEPSEEK_THINKING_MODE=disabled`、`LLM_VLLM_DISABLE_THINKING=false`、`LLM_TIMEOUT=60`、`LLM_MAX_RETRIES=2`。
  - 检索与重排：`EMBEDDING_MODEL=BAAI/bge-m3`（`revision=5617a9f61b028005a4858fdac845db406aefb181`）、`CROSS_ENCODER_MODEL=BAAI/bge-reranker-v2-m3`、`EMBEDDING_DEVICE=auto`、`CROSS_ENCODER_DEVICE=auto`、`ENABLE_BM25=true`、`ENABLE_RRF=true`、`ENABLE_RERANKER=true`、`ENABLE_QUERY_REWRITE=true`、`ENABLE_UNIFIED_QUERY_PLANNER=true`、`ENABLE_FUSED_REWRITE_FILTER=true`、`TOP_K=5`、`RERANK_TOP_N=3`。
  - Agent 预算与压缩：`AGENT_MAX_STEPS=8`、`AGENT_MAX_TOOL_CALLS=12`、`AGENT_RUN_TIMEOUT=120`、`AGENT_CONTEXT_CHAR_LIMIT=60000`、`AGENT_TOOL_OUTPUT_LIMIT=8000`、`AGENT_MAX_TOKENS=4000`、`AGENT_MAX_REPEAT=2`、`CONTEXT_TOOL_COMPACTION_PRESSURE=0.6`、`AGENT_TOOL_BACKEND=local`、`MAIL_PROVIDER=simulated`。

### 105 题端到端门禁结果（vs 2026-12-06 基线）

| 指标 | 门禁阈值 | 2026-12-06 基线 | 2026-12-19 冻结实跑 | 门禁状态 |
|---|---|---|---|---|
| 评测任务数 (`n_tasks`) | `>= 100` | `105` | **`105`**（`105/105` 完成） | **PASS** |
| 评分成功率 (`scoring_status=ok`) | — | `104/105`（1 题 Judge 报错） | **`105/105`（0 报错）** | **PASS** |
| 综合任务通过率 (`task_success_rate`) | `>= 80.00%` | `80.95%` (`85/105`) | **`80.00%` (`84/105`)** | **PASS** |
| LLM Judge 语义通过率 (`judge_success`) | 参考项 | `86.67%` (`91/105`) | **`90.48%` (`95/105`, `+3.81 pp`)** | — |
| 工具调用覆盖准确率 (`tool_accuracy`) | `>= 80.00%` | `82.86%` (`87/105`) | **`88.57%` (`93/105`, `+5.71 pp`)** | **PASS** |
| 禁用工具违规率 (`forbidden_tool_violation_rate`) | `<= 0.00%` | `0.00%` (`0/105`) | **`0.00%` (`0/105`)** | **PASS** |
| 超步上限率 (`max_steps_reached_rate`) | `<= 5.00%` | `0.95%` (`1/105`) | **`3.81%` (`4/105`)** | **PASS** |
| 平均工具步数 (`avg_steps`) | 参考项 | `2.76` | **`3.80`** | — |
| 历史 4 道 C 类题 (`draft-007` / `detail-004` / `send-006` / `detail-010`) | 专项追踪 | `0/4` 全部失败 | **`3/4` 通过**（前 3 题转绿，`detail-010` 跨语种未命中） | — |

- **离线门禁验证**：`scripts/check_agent_eval_gate.py --input data/eval_results/agent_eval.json` 返回 **`PASS` (`rc=0`)**，`--freshness-only` 返回 `mismatches: []`。
- **说明**：`task_success_rate` 同时受 LLM Judge 与确定性执行契约（工具状态、必填期望工具、禁用工具、步数上限与工具断言）双重门控；本轮有 11 题语义已获 Judge 认可但因未满足题库硬性工具覆盖或步数契约而被门控记为未通过（原卷未做任何修改）。

### `search_emails` 慢查治理前后延迟对比（5,000 封索引，开启 Cross-Encoder 重排）

本轮对 `search_emails` 施加 `rerank_limit <= 30` 候选上限、引导默认 `limit <= 5` 并接入阶段耗时/设备埋点后，端到端检索延迟尾部毛刺大幅收敛：

| 评测批次 | 调用次数 | `avg` | `p50` | `p95` | `max` | 备注 |
|---|---:|---:|---:|---:|---:|---|
| 2026-12-06 基线 | 151 | `2,720.6 ms` | `791.4 ms` | `14,901.5 ms` | `51,617.1 ms` | 无 `rerank_limit` 硬上限，大候选集触发长尾重排 |
| 2026-12-19 冻结实跑（全量） | 209 | **`571.0 ms`** | **`490.0 ms`** | **`692.2 ms` (`-95.4%`)** | `22,046.0 ms` | 含首题首次模型冷加载 `22.05s` |
| 2026-12-19 冻结实跑（稳态） | 208 | **`467.8 ms`** | **`490.0 ms`** | **`688.0 ms`** | **`799.4 ms`** | 剔除首题冷加载后，最大单次耗时 `< 0.8s` |

- **阶段耗时与硬件分布（`n=207` 有埋点调用）**：`embed_ms` `p50=215.4 ms / p95=307.8 ms`、`fts_ms` `p50=18.7 ms / p95=39.9 ms`、`rerank_ms` `p50=244.7 ms / p95=435.1 ms`；`rerank_pairs` `p50=20 / p95=30 / max=30`（硬上限 100% 生效）；`rerank_device`：`cuda=198`、`cache=5`、`none=4`。

### 历史 30 题检索消融边界声明

历史配对实验曾记录 30 题合成子集的检索上下文召回率对比（2026-11-02 配对验收 V2 混检 `66.67%` → V7 Cross-Encoder 重排 `86.67%`，归档于 [docs/validation/2026-11-02/release-acceptance.md](docs/validation/2026-11-02/release-acceptance.md)；更早期的 V1–V7 30 题消融 `61.67%` → `80.00%` 见 [docs/evaluation.md](docs/evaluation.md)）。该数据**仅属于 `n=30` 合成子集的方向性检索消融**，样本量小且不包含多步工具规划与审批契约，**不代表完整端到端 Agent 成功率**；端到端主质量门禁一律以上方 105 题防篡改 EvalOps 成绩为准。

### 离线零外网回归测试

在冻结提交 `44c8c2f` 上执行 `scripts/offline_tests.py tests/ -q`（经 `sys.addaudithook` 阻断全部 `socket.connect`、源码写盘与 `.env`/凭据读取）：
- **全量回归**：**`2,467 passed, 3 skipped, 190 subtests passed, 0 failed`**（3 项为 POSIX 平台差异跳过，0 清理报错）；
- **LangGraph HITL 专项门禁**（`tests/test_approval_graph.py`）：**`28 passed, 0 skipped`**。

---

## 核心工程能力

### 1. Agent Harness 与可靠性底座
- **双水位上下文压缩（`core/tool_compaction.py` + `core/tool_results.py`）**：按 `CONTEXT_TOOL_COMPACTION_PRESSURE=0.60` 压力阈值门控触发历史工具结果压缩，保留 `45–60` 字核心正文摘要并将完整原始载荷落盘至 `ToolResultStore` 供 `get_tool_result` 按需回读；评测侧 `judge_material()` 按引文优先级执行 24,000 字符结构化裁剪，消除 Judge 预算溢出。
- **检索慢查预算治理与埋点（`agents/tools.py` + `core/retriever.py` + `core/reranker.py`）**：`search_emails` 硬限制 `rerank_limit <= 30`、引导默认 `limit <= 5`，按任务隔离 `SEARCH_PAGES` 分页缓存，在 `trace.jsonl` 输出无正文阶段耗时（`embed_ms`、`fts_ms`、`rerank_ms`、`rerank_pairs`、`rerank_device`）；索引清单使用 LF 归一化哈希（`core/index_manifest.py`）根治 Windows CRLF 配置指纹漂移。
- **CWE-22 统一 409 路径沙箱（`core/storage_paths.py`）**：`resolve_index_data_path()` 在 `Path.resolve()` 与文件系统 `stat()` 之前拦截 UNC/Win32 设备路径、盘符相对路径、NTFS ADS、保留设备名与控制字符，拒绝指向内部 SQLite / 审计日志 / 凭据 / Chroma 目录的输入，对外返回统一脱敏 HTTP 409。
- **SQLite `BEGIN IMMEDIATE` 审批幂等与人工对账（`agents/approvals.py`）**：原子抢占审批状态并校验 `payload_hash` 完整性；外部执行超时或状态不明时落盘 `unknown`/`executing`，禁止自动重试，仅允许人工核实后经 `POST /agent/approvals/{id}/reconcile` 结案。
- **全离线 `sys.addaudithook` 零外网回归套件（`scripts/offline_tests.py`）**：隔离状态目录、禁用 dotenv、审计钩子拦截任何外网连接和工作区写入，确保 `2,467+` 项回归在纯离线 CI 环境可确定性复现。

### 2. 持久化 LangGraph HITL 与 SSE 断点续跑
- **5 节点队列安全拓扑（`agents/approval_graph.py`）**：`plan → exec_safe_tools → plan`、`plan → prepare_approval → human_review (interrupt/resume) → finalize → END` 与 `plan → finalize → END`。
- **`SqliteSaver` WAL 持久化与 `interrupt()` 首行铁律**：检查点启用 WAL + `busy_timeout=30000ms`；`node_human_review` 函数体首条语句强制为 `interrupt(...)`（由 AST 测试强制校验），保证断点恢复重放节点时不重复触发任何副作用。
- **跨进程强杀续跑与幂等重放（`api/graph_routes.py`）**：
  - `POST /chat/graph/agent/stream`：SSE 流式输出 `token` / `tool_start` / `tool_end` / `approval_required` / `error` / `done`，遵循 HTTP/2 合规响应头（`Cache-Control: no-cache`、`X-Accel-Buffering: no`，不发送 `Connection: keep-alive`），确保外部异常或提前退出均兜底输出脱敏终态 `error` + `done` 帧；
  - `POST /chat/graph/agent/resume`：进程被 `SIGKILL` / 重启后可基于同一 WAL 检查点无缝恢复审批执行；重复提交相同决策返回 `idempotent_replay=true` 且外部 provider 执行 `0` 次，提交冲突决策返回 `409`；引用计数延迟关闭机制保证 Windows 句柄干净释放。

### 3. 硬化 FastMCP 服务与私有化模型兼容
- **非阻塞并发与跨重试幂等（`mcp_server.py` + `agents/mcp_adapter.py`）**：通过 `_offload_sync`（`anyio.to_thread.run_sync` 保留 `ContextVar`）卸载全部阻塞工具与资源调用；跨重试传递确定性 `_meta` 幂等键（基于 `operation_key` + 参数摘要，剔除单次 `run_id`）绑定 `ExecutionScope`；预提交/参数校验失败严格保留 `error` 语义，不误报为 `unknown`。
- **网络与安全加固**：`MCP_PUBLIC_URL` 解析禁止向客户端吐出 `0.0.0.0`/`::` 不可达元数据地址；显式配置 `TransportSecuritySettings` DNS 重绑定防护、可选 `StaticBearerTokenVerifier`、`MCP_ALLOWED_TOOLS` 白名单、`MCP_READ_ONLY_MODE` 只读模式与结构化审计 JSONL。
- **通用 OpenAI 兼容与 vLLM / Qwen3 支持（`core/model_clients.py` + `core/model_outcomes.py`）**：提供通用 `LLM_*` 配置别名（兼容回退 `DEEPSEEK_*`）；HTTP/1.1 Keep-Alive SSE 尾包排空复用连接；在维持 OpenAI SDK `max_retries=0` 契约的前提下实现 HTTP `429/502/503/504` 有界指数退避（受 `deadline` 与 `cancel_event` 约束）；提供面向 vLLM / SGLang 的显式 opt-in 开关 `LLM_VLLM_DISABLE_THINKING`（注入 `chat_template_kwargs.enable_thinking=false`）以及非流式 `strip_thinking_tags()` 与流式 `_LeadingThinkFilter` 思考标签剥离。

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

## 配置说明

完整配置见 [`.env.example`](.env.example)。`LLM_*` 优先于 `DEEPSEEK_*`；Docker、反向代理或远程访问必须配置高强度随机 `API_AUTH_TOKEN`。

| 配置 | 默认值 | 说明 |
|---|---|---|
| `LLM_API_KEY` / `DEEPSEEK_API_KEY` | 空 | OpenAI 兼容或 DeepSeek API 密钥 |
| `LLM_BASE_URL` / `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | 远端或本地 vLLM OpenAI 兼容端点 |
| `LLM_MODEL` / `DEEPSEEK_MODEL` | `deepseek-v4-flash` | 主生成与默认规划模型 |
| `DEEPSEEK_THINKING_MODE` | `disabled` | 仅作用于官方 DeepSeek V4 模型客户端（`enabled` / `disabled`） |
| `LLM_VLLM_DISABLE_THINKING` | `false` | 显式 opt-in：为 vLLM/SGLang 端点注入 `chat_template_kwargs.enable_thinking=false` |
| `LLM_MAX_RETRIES` | `2` | 应用层对瞬时 `429/502/503/504` 的有界指数退避重试次数（SDK `max_retries=0`） |
| `EMBEDDING_MODEL` / `EMBEDDING_DEVICE` | `BAAI/bge-m3` / `cpu` | 嵌入模型与设备（有 CUDA 可设 `auto`） |
| `CROSS_ENCODER_MODEL` / `CROSS_ENCODER_DEVICE` | `BAAI/bge-reranker-v2-m3` / 随嵌入 | Cross-Encoder 重排模型与设备（有 CUDA 可设 `auto`） |
| `ENABLE_BM25` / `ENABLE_RRF` | `true` / `true` | 混合检索与 RRF 融合 |
| `ENABLE_RERANKER` / `ENABLE_QUERY_REWRITE` | `false` / `false` | 默认 V2 轻量模式；本次 105 题实跑均开启为 `true` |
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

高风险审批提供两条协同路径：
- **REST 审批单模式**（`/chat/agent` + `/agent/approvals/{id}/approve|reject|reconcile`）；
- **持久化 LangGraph HITL 模式**（`/chat/graph/agent/stream` 触发 `approval_required` 中断并将状态持久化至 WAL 检查点，即便服务重启后仍可通过 `POST /chat/graph/agent/resume` 带 `decision: approve|reject` 幂等续跑）。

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

暴露能力包括与 `agents/tool_registry.py` 同源的 Tools、Resources（`email://{email_id}`、`email-corpus://stats`）及 Prompts（`draft_reply_prompt`、`summarize_emails_prompt`），并内置 `anyio.to_thread.run_sync` 非阻塞卸载、确定性 `_meta` 幂等键、DNS 重绑定防护、白名单/只读策略与审计查询（`GET /agent/mcp-audit`）。

---

## Gmail Read-only Sync 与 163 本地同步

- **Gmail 只读同步**：使用与草稿权限隔离的 `gmail.readonly` scope，输出至 `.gitignore` 忽略的 `data/real_emails/` 与 `data/mail_sync/`：
  ```powershell
  .\.venv\Scripts\python.exe scripts\sync_gmail_readonly.py --index
  ```
- **Windows 163 邮箱同步与自动索引**：在 `.env` 中启用 `MAIL_AI_INDEX_ENABLED=true`（及可选 `MAIL_SCHEDULER_ENABLED=true`），同步后的已验证邮件正文将自动发布新索引代并保留原始来源与覆盖度元数据；163 授权码由本机 Windows DPAPI 加密保护（不可直接挂载至 Linux 容器解密）。

---

## Trace、Eval 与离线回归测试

### 1. 全量离线回归（零外网）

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

### 3. 复现 105 题冻结评测与离线门禁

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
  eval_contract.py / evalops.py 防篡改 EvalOps 契约与失败归因报告
  mail_providers.py            Simulated / Gmail draft-only 审批执行器
core/
  pipeline.py / retriever.py   混合检索（bge-m3 + FTS5/BM25 + RRF）主链路
  reranker.py                  Cross-Encoder / LLM 重排器与熔断降级
  model_clients.py             通用 LLM_* 封装、Keep-Alive 连接池、429/5xx 退避与 Qwen3 支持
  model_outcomes.py            流式/非流式 <think> 剥离与输出完整性校验
  storage_paths.py             CWE-22 索引路径沙箱与统一 409 防护
  tool_compaction.py           双水位工具结果压缩与摘要保留
  index_manifest.py            LF 归一化索引代清单与原子切换
mcp_server.py                  独立 FastMCP 服务端（非阻塞卸载 + DNS 重绑定防护）
frontend/app.py                Streamlit 交互前端
scripts/                       索引重建、离线回归、105 题 EvalOps 评测与门禁脚本
tests/                         2,467+ 项离线自动化测试套件
docs/                          个人部署、企业级演进蓝图、架构与历史验收文档
```

---

## 延伸文档与架构边界

- **企业多租户、高并发与离线内网部署**：[**docs/enterprise-deployment.md**](docs/enterprise-deployment.md)（OIDC/JWT、租户命名空间 `thread_id`、向量 pre-filter、KMS/Vault、PostgreSQL/Qdrant/Redis 演进、2× A10/L40 + vLLM Qwen3-32B 必踩 5 坑与分布式审批 Lease/Fencing Token）。
- **个人单机与本机 Docker Compose**：[docs/personal-deployment.md](docs/personal-deployment.md)、[docs/state-retention-and-recovery.md](docs/state-retention-and-recovery.md)。
- **系统设计与历史记录**：[docs/architecture.md](docs/architecture.md)、[docs/evaluation.md](docs/evaluation.md)（历史 V1–V7 30 题消融归档）。
