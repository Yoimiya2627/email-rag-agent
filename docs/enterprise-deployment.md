# 企业级私有化与高并发部署演进蓝图

本文档面向企业私有化部署、解决方案架构（FDE）与后端基础设施评审，明确界定当前开源版本的**单主单机架构边界**，并给出向**企业多租户、高并发与完全离线内网（如 2× A10 / L40 + vLLM Qwen3-32B）**演进的落地架构、核心数据契约、配置清单与高频生产陷阱防线。

> 当前版本冻结代码与 105 题门禁评测口径见 [README.md](../README.md)；个人单机与本机 Docker Compose 部署见 [个人单机部署](personal-deployment.md)。

---

## 1. 当前边界：单主单节点（Single-Owner / Single-Node）

当前主干代码刻意围绕“单主可审计、零外部强依赖、可离线全量验证”设计，其硬性运行边界如下：

| 维度 | 当前实现 | 不可直接跨界扩展的原因 |
|---|---|---|
| 身份模型 | 单一 `API_OWNER_ID` + 静态 `API_AUTH_TOKEN`（MCP 对应 `MCP_OWNER_ID` + `MCP_AUTH_TOKEN`） | Token 仅代表单一可信 owner，不具备多租户鉴权、RBAC 或租户级配额隔离 |
| 进程模型 | FastAPI + Uvicorn `--workers 1`；`MAX_ACTIVE_REQUESTS=4`、`MAX_BACKGROUND_JOBS=2` | 进程内 `_thread_locks`、`_runtime_cache`、BM25 缓存与 `AdmissionGate` 不跨 worker 共享 |
| 持久化 | 本地 SQLite WAL（`sessions`、`approvals`、`jobs`、`tool_results`、`graph_checkpoints`）+ 嵌入式 ChromaDB + 本地 FTS5 sidecar | 单机文件锁与磁盘 I/O 边界，不支持多副本水平扩展 |
| 密钥与邮箱 | Windows DPAPI 保护本地 163 IMAP 授权码；Gmail OAuth token 文件静态只读挂载（draft-only，未开启真实发送） | DPAPI 绑定当前 Windows 用户上下文，不可移植至 Linux 容器或多用户场景 |
| SSE 桥接 | `api/graph_routes.py` 后台线程 + 有界 `queue.Queue` + `asyncio.to_thread(events.get, True, 0.2)` | 每个活跃连接占用 1 个工作线程，且 `/resume` 持有无超时 `_thread_guard(blocking=True)` |

**生产硬红线**：在完成下述改造前，**严禁**对当前镜像设置 `--workers > 1` 或 Kubernetes `replicas > 1` 共享同一 SQLite / Chroma 挂载卷。

---

## 2. 单主边界 → 企业多租户演进

```mermaid
flowchart LR
    Client["Web / Internal Client"] --> GW["Ingress / API Gateway<br/>(OIDC JWT + Rate Limit + SSE No-Buffer)"]
    GW --> API["Stateless API Pods<br/>(FastAPI + Async LangGraph)"]
    GW --> MCP["MCP Resource Server<br/>(OAuth 2.1 + Per-Request Scope)"]
    API --> PG[("PostgreSQL Primary<br/>(Checkpoints + Approvals + Sessions)")]
    API --> VDB[("Qdrant / Milvus<br/>(Tenant Pre-Filter HNSW)")]
    API --> LEX[("OpenSearch / PGroonga<br/>(Tenant-Routed BM25)")]
    API --> REDIS[("Redis Streams + ARQ<br/>(SSE Fan-out + Async Jobs)")]
    API --> TEI["TEI Containers<br/>(bge-m3 + bge-reranker-v2-m3)"]
    API --> VLLM["vLLM Cluster<br/>(2x A10/L40 Qwen3-32B)"]
    API --> KMS["Vault / KMS<br/>(Envelope AES-256-GCM)"]
    MCP --> PG
    MCP --> VDB
```

### 2.1 认证鉴权与可信上下文注入
- **OIDC / JWT 鉴权**：在 API Gateway 与 FastAPI 鉴权层接入企业 IdP（Keycloak / Okta / Entra ID），通过缓存 JWKS 校验短生命周期 JWT（`iss`、`aud`、`exp`、`nbf`），从不可篡改的 claims 提取 `(tenant_id, user_id, roles)` 并构造请求级 `Identity` / `ExecutionScope`。
- **禁止信任客户端透传身份**：所有状态查询、检索过滤条件、审批单归属与审计日志均以服务端解析的 `tenant_id` 为唯一隔离键，严禁允许请求体或自定义 Header 覆盖租户字段。

### 2.2 租户命名空间化 `thread_id`（根治存在性神谕与跨租户锁竞争）
- 当前 `api/graph_routes.py` 在单主语义下按原始 `thread_id` 查询 checkpoint，对非本人线程返回 `403`、不存在返回 `404`。若原样搬入多租户环境会引发两类高危问题：
  1. **404 vs 403 存在性神谕（Existence Oracle）**：攻击者可借状态码差异枚举其他租户是否创建了特定业务 `thread_id`；
  2. **跨租户锁竞争与 DoS**：不同租户选用相同业务编号（如 `ticket-2026-001`）时会竞争同一把 `_thread_locks` 或撞库冲突。
- **标准改造**：存储层主键与分布式锁键统一强制拼装命名空间 **`{tenant_id}:{thread_id}`**（校验 `tenant_id` / `thread_id` 字符集无分隔符歧义，或使用 HMAC 派生内部键）；所有读写严格限定在当前 `tenant_id` 前缀内，未命中一律返回统一 `404`，彻底消除跨租户锁干扰与存在性探测。

### 2.3 向量检索租户级 Pre-Filter（防 0.1% 选择率 HNSW 召回崩塌）
- **真坑**：若在全局共享的 HNSW 向量索引上先做全局 ANN 搜索再按 `tenant_id` 做 **post-filter**，当单租户语料占比仅 `0.1%`（如 1,000 个租户共享千万级邮件片段）时，HNSW 贪心图遍历返回的近邻几乎全部属于其他租户，过滤后结果集塌缩至 0 条或召回率暴跌。
- **标准改造**：
  - **中小租户**：采用支持 **tenant-aware HNSW pre-filter** 的向量引擎（Qdrant `is_tenant: true` payload index / Milvus Partition Key），在图边扩展阶段按租户索引剪枝，同时避免回退到全表暴力扫描；
  - **大租户（单租户百万级以上邮件）**：通过路由表映射至独立 Collection / Shard，隔离大租户的内存占用与索引段合并抖动；
  - **词法侧对称隔离**：OpenSearch 按 `routing=tenant_id` 分片或 PostgreSQL 按 `tenant_id` 建分区表/复合索引，确保 RRF 融合前向量与词法两路均满足硬隔离。

### 2.4 Linux 密钥托管与 MCP 多租户透传
- **KMS / Vault 信封加密替代 Windows DPAPI**：在 Linux/K8s 部署中接入 HashiCorp Vault Transit 或云 KMS，采用**信封加密（DEK + AES-256-GCM）**持久化 IMAP/Exchange/OAuth 凭据，将 `tenant_id || account_id || key_version` 绑定为 AEAD **AAD**，防止密文被跨租户替换挪用，并支持在线密钥轮换。
- **MCP 多租户 `owner_id` 透传**：将当前静态 `MCP_OWNER_ID` + `MCP_AUTH_TOKEN` 升级为 OAuth 2.1 Resource Server（受众受限的 JWT / RFC 8693 Token Exchange），每次工具调用由服务端鉴权中间件从已验签 claims 派生 `ExecutionScope(tenant_id, owner_id)`；MCP `_meta` 仅承载 `idempotency_key` 与受控时钟等操作元数据，**绝不**从 `_meta` 采信租户身份。

---

## 3. 存储与并发扩展

| 组件 | 当前单机实现 | 企业高并发目标栈 | 关键工程改造要点 |
|---|---|---|---|
| LangGraph Checkpointer | `SqliteSaver` WAL (`graph_checkpoints.sqlite3`) | **PostgreSQL + `langgraph-checkpoint-postgres` (`AsyncPostgresSaver`)** | 走连接池；使用 PgBouncer 事务池化时需关闭 psycopg prepared statements（`prepare_threshold=None`）并配置冷 checkpoint 归档 |
| 审批与会话状态 | SQLite `BEGIN IMMEDIATE` (`approvals.sqlite3` / `sessions.sqlite3`) | **PostgreSQL**（行锁 `SELECT ... FOR UPDATE SKIP LOCKED`） | 审批表按 `(tenant_id, operation_key)` 建唯一约束；状态流转必须走主库强一致事务，仅历史列表查询允许走只读副本 |
| 向量 + 词法检索 | 嵌入式 Chroma + 本地 FTS5 sidecar | **Qdrant / Milvus** + **OpenSearch / PGroonga** | 通过 Collection Alias 实现索引代原子切换与零停机重建，继承当前 `index_manifest` 的配置/切块指纹校验语义 |
| 后台任务与准入 | 进程内 `JobManager` (`MAX_BACKGROUND_JOBS=2`) + `AdmissionGate` (`MAX_ACTIVE_REQUESTS=4`) | **Redis + ARQ / Celery** 异步队列 + 分布式令牌桶 | 按租户配额拆离“实时问答”与“批量同步/索引”队列，避免单租户大邮箱导入饿死在线请求 |
| SSE 流式与线程锁 | `threading.Thread` + `queue.Queue` + `to_thread` 0.2s 轮询 + 无超时 `_thread_guard` | **全异步 `asyncio.Queue` / Redis Streams + PubSub SSE 扇出** | 消除每连接占 1 线程与 200ms 轮询损耗；`/resume` 换用带租约 TTL 的分布式互斥锁（争用超时快速返回 `409/503` + `Retry-After`），并支持断线后按 `Last-Event-ID` 补发事件 |

---

## 4. 离线内网私有化部署（如 2× A10 / L40 + vLLM Qwen3-32B）必踩 5 坑与配置清单

企业内网通常处于完全断网环境，典型算力配置为 **2× A10 (24GB)**（AWQ / FP8 量化 Qwen3-32B 或 BF16 Qwen3-14B）或 **2× L40 / L40S (48GB)**（TP=2 BF16 Qwen3-32B）。上线前必须堵死以下 5 个高频生产坑：

### 坑 1：Qwen3 思考标签错位与流式 TTFB 恶化
- **现象**：部分 `Qwen3-*-Thinking-2507` 模板会在流式输出中省略开头 `<think>`、仅在思考结束处吐出孤立 `</think>`；若完全依赖客户端做全量缓冲剥离，会彻底破坏流式 TTFB，甚至在异常截断时吞掉正文。
- **正解**：**强烈建议在 vLLM 服务端开启 `--reasoning-parser qwen3`**，由推理引擎在 token 级直接拆分 `reasoning_content` 与 `content`，既根治孤立 `</think>` 错位，又保持流式 TTFB 零劣化。
- **代码开关边界**：本仓库的 `LLM_VLLM_DISABLE_THINKING=true`（向 `extra_body.chat_template_kwargs` 注入 `{"enable_thinking": false}`）是**面向 vLLM / SGLang 非官方 DeepSeek 端点的显式 opt-in 开关**（默认 `false`），适用于需要彻底关闭思考以压缩短路由/摘要耗时的场景；严禁对拒绝未知 `extra_body` 字段的第三方 OpenAI 兼容网关盲目开启。

### 坑 2：Embedding / Reranker 与 vLLM 争抢显存触发 OOM
- **现象**：vLLM 默认 `--gpu-memory-utilization 0.90` 会吃满绝大部分显存。若把 `BAAI/bge-m3` 与 `BAAI/bge-reranker-v2-m3` 留在 FastAPI 进程内共享同一张 GPU，并发稍高就会触发 `CUDA out of memory` 或驱动级 PCIe 显存换页雪崩。
- **正解**：将嵌入与重排彻底拆离至独立 **HuggingFace TEI（Text Embeddings Inference）** 容器（暴露标准 `/v1/embeddings` 与 `/v1/rerank`），部署在独立 CPU 节点或专用小卡；同时在全链路强制 `HF_HUB_OFFLINE=1`、只读挂载离线模型缓存卷并锁定 `revision`。

### 坑 3：反向代理缓冲 SSE 与 HTTP/2 违禁响应头
- **现象**：Nginx / Ingress 默认开启响应缓冲会导致 SSE token 成批卡顿；若按 HTTP/1.1 习惯向响应头注入 `Connection: keep-alive`，经过 HTTP/2 网关（Envoy / ALB / Nginx HTTP/2）会直接触发 RFC 9113 `PROTOCOL_ERROR` 断流。
- **正解**：本仓库 `api/graph_routes.py` 与 `api/main.py` 已遵守 HTTP/2 规范（只发 `Cache-Control: no-cache` 与 `X-Accel-Buffering: no`，**绝不加** `Connection: keep-alive`）。反代必须配套 `proxy_buffering off;`、`proxy_http_version 1.1;`、`proxy_set_header Connection "";` 与足够的 `proxy_read_timeout`。

### 坑 4：`SIGTERM` 优雅停机顺序颠倒导致审批半写或流静默截断
- **现象**：K8s 滚动升级直接向进程发 `SIGTERM` 时，若未等负载均衡摘流就关闭连接池，或强杀正在执行 `prepare_approval → human_review` 交接的请求，会导致客户端收到残缺 SSE 或审批状态落盘不完整。
- **正解**：严格按五步排空顺序执行：
  1. `preStop` Hook 将 `/ready` 切为 `503` 并等待 `5–10s`，让 Ingress / Endpoints 摘除流量；
  2. 停止新请求入队，通知只读 SSE 流尽早退出并写出终态 `error` + `done` 帧；
  3. **保护审批交接窗口**（对齐当前 `approval_handoff` 语义）：允许已进入 `prepare_approval` 的请求完成审批单与 checkpoint 原子提交；
  4. 按序释放连接池（HTTP LLM client → Checkpointer / PostgreSQL pool → Redis）；
  5. 配置 `terminationGracePeriodSeconds >= AGENT_RUN_TIMEOUT + 30`（建议 `150s`）。

### 坑 5：离线 Tool-Calling 解析器、上下文窗口与 MCP DNS 重绑定遗漏
- **现象**：vLLM 未开工具调用解析器会导致 `search_emails` 等 function call 退化为纯文本；容器内 MCP Server 若未显式设置 `MCP_PUBLIC_URL` 与 Host/Origin 白名单，会导致 OAuth 元信息回传不可达的 `0.0.0.0` 或触发内网域名拦截。
- **正解**：vLLM 必开 `--enable-auto-tool-choice --tool-call-parser hermes` 并让 `--max-model-len` 与 `MODEL_CONTEXT_TOKENS` 对齐；MCP Server 显式设置 `MCP_PUBLIC_URL`、`MCP_ALLOWED_HOSTS`、`MCP_ALLOWED_ORIGINS`，并通过 `SSL_CERT_FILE` 挂载内网自签 CA（严禁关闭 TLS 证书校验）。

### 离线私有化配置清单（vLLM + TEI + Nginx + K8s）

```bash
# 1) vLLM (2x L40 48GB BF16 示例；2x A10 24GB 改用 AWQ/FP8 量化权重)
vllm serve /models/Qwen3-32B \
  --served-model-name Qwen/Qwen3-32B \
  --tensor-parallel-size 2 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.88 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  --host 0.0.0.0 --port 8000

# 2) 独立 TEI 容器（Embedding + Reranker 与 vLLM 显存彻底隔离）
text-embeddings-router --model-id /models/bge-m3 --port 8081 --offline
text-embeddings-router --model-id /models/bge-reranker-v2-m3 --port 8082 --offline
```

```env
# 3) 应用侧关键环境变量（ConfigMap + Vault/KMS Secret 注入）
LLM_BASE_URL=http://vllm-svc.internal:8000/v1
LLM_MODEL=Qwen/Qwen3-32B
LLM_API_KEY=<injected-from-vault>
LLM_VLLM_DISABLE_THINKING=false      # vLLM 已配 --reasoning-parser qwen3；需彻底关闭思考时再显式改 true
LLM_MAX_RETRIES=2
LLM_RETRY_BASE_DELAY=0.25
LLM_RETRY_MAX_DELAY=4.0
MODEL_CONTEXT_TOKENS=32768
HF_HUB_OFFLINE=1
MCP_HOST=0.0.0.0
MCP_PORT=8001
MCP_PUBLIC_URL=https://mcp.internal.example/mcp
MCP_ALLOWED_HOSTS=mcp.internal.example
MCP_ALLOWED_ORIGINS=https://api.internal.example
```

```nginx
# 4) Nginx / Ingress SSE 反代片段（HTTP/2 兼容，禁止注 Connection: keep-alive）
location /chat/ {
    proxy_pass http://email_agent_api;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_buffering off;
    proxy_cache off;
    proxy_read_timeout 300s;
    add_header X-Accel-Buffering no;
}
```

```yaml
# 5) Kubernetes Pod 优雅排空与探针核心片段
spec:
  terminationGracePeriodSeconds: 150
  containers:
    - name: api
      readinessProbe:
        httpGet: { path: /ready, port: 8000 }
        periodSeconds: 5
        failureThreshold: 2
      lifecycle:
        preStop:
          exec:
            command: ["/bin/sh", "-c", "sleep 8"]
```

---

## 5. 分布式写操作幂等与可观测性

### 5.1 从单机 `unknown` 人工对账到分布式 Lease + Fencing Token
- **当前单机边界**：`ApprovalStore` 利用 SQLite `BEGIN IMMEDIATE` 原子抢占 `pending → executing`；外部邮件动作超时或报错时落盘 `unknown` 并保留 `payload_hash`，强制人工核查远端结果后调用 `POST /agent/approvals/{id}/reconcile` 结案，绝不自动重放。
- **分布式演进三件套**：
  1. **Approval Lease TTL**：PostgreSQL 审批表引入 `lease_owner`、`lease_expires_at`，执行器原子认领有限租约并心跳续期，Worker 宕机后租约超时自动进入对账通道而非永久死锁；
  2. **Monotonic Fencing Token**：每次认领自增单调 `fencing_token`（`BIGINT`），写回终态或经邮件出站代理（Outbox Proxy）提交时强制核验 `fencing_token = current_token`，阻断 GC 停顿或网络分区恢复后的僵尸 Worker 造成脑裂双发；
  3. **异步对账 Worker（Reconciliation Worker）**：扫描租约过期的 `executing` / `unknown` 记录，**先只读查询远端邮箱/邮件网关状态**再决定结案为 `approved` / `failed` 或升级人工工单。

```sql
-- PostgreSQL 多租户审批核心表与 Fencing 认领语义示意
CREATE TABLE approvals (
    tenant_id        TEXT NOT NULL,
    approval_id      UUID NOT NULL,
    operation_key    TEXT NOT NULL,
    payload_hash     CHAR(64) NOT NULL,
    status           TEXT NOT NULL CHECK (status IN ('pending','executing','approved','rejected','failed','unknown')),
    fencing_token    BIGINT NOT NULL DEFAULT 0,
    lease_owner      TEXT,
    lease_expires_at TIMESTAMPTZ,
    correlation_msgid TEXT,
    PRIMARY KEY (tenant_id, approval_id),
    UNIQUE (tenant_id, operation_key)
);
-- 认领：仅允许 pending 状态原子推进并自增 fencing_token
UPDATE approvals
   SET status = 'executing', lease_owner = $1, lease_expires_at = NOW() + INTERVAL '30 seconds',
       fencing_token = fencing_token + 1
 WHERE tenant_id = $2 AND approval_id = $3 AND status = 'pending'
 RETURNING fencing_token, payload_hash, correlation_msgid;
```

- **关键红线：RFC 822 `Message-ID` 绝不等价于服务端幂等**：SMTP `DATA` 与 Gmail `users.drafts.create` / `messages.send` **不会**按客户端自定义的 `Message-ID` 头做服务端去重——若远端已落盘但响应超时后带着同一 `Message-ID` 盲目重试，远端仍会生成两封草稿或发出两封重复邮件。因此，`Message-ID`（存储于上表 `correlation_msgid`）**仅作为对账 Worker 的只读查询关联标记**（用于检索“上一跳是否已送达”），绝不可当作自动重试的幂等键。

### 5.2 可观测性与自适应限流退避
- **OpenTelemetry 端到端链路追踪**：以 W3C `traceparent` 贯穿 FastAPI → LangGraph 节点（`plan` / `exec_safe_tools` / `prepare_approval` / `human_review` / `finalize`）→ MCP `_meta` → vLLM / TEI / PostgreSQL / 向量库 Span；严格继承当前 `agents/tracing.py` 的**无正文脱敏约束**，Span 属性只记录耗时、状态码、阶段计数与摘要哈希，严禁写入邮件正文、收件人 PII 或原始审批载荷。
- **Prometheus 核心指标与告警基线**：

| 指标 | 观测目标 | 建议 SLO / 告警触发线 |
|---|---|---|
| `search_emails_stage_duration_seconds{stage="embed\|fts\|rerank"}` | 拆解检索与重排慢查退化 | `p95 < 1.0s`；连续 5m `p95 > 2.0s` 触发 P2 |
| `rerank_pairs_bucket` / `rerank_device_total` | 防止候选数失控或 GPU 静默回退 CPU | `rerank_pairs <= 30`；CPU fallback 突发触发 P2 |
| `approval_unknown_total` | 捕获远端不确定写操作 | 任意增量触发对账队列；未决超时 `> 15m` 触发 P1 人工值守 |
| `llm_retry_total{status_code}` / `sse_active_streams` | 追踪上游限流拥塞与长连接饱和 | 429/503 重试率 `> 5%` 触发租户降级与熔断告警 |
| `graph_interrupt_total` / `graph_resume_replay_total` | 监控 HITL 挂起积压与重复回调 | 冲突 409 激增提示前端防抖失效或异常重放 |

- **自适应 `Retry-After` 退避与熔断**：当前 `core/model_clients.py` 已在保持 OpenAI SDK `max_retries=0` 下实现 `429/502/503/504` 的有界指数退避（受 `deadline` 与 `cancel_event` 约束）；企业多副本环境下应进一步解析上游 `Retry-After` 响应头并叠加 Full Jitter 与按模型/租户维度的分布式熔断器，避免上游限流期间多副本同步重试引发惊群雪崩。

---

## 6. 企业上线前分级验收清单

在将系统从单主单机迁移至多租户内网集群后，上线前建议按以下门禁逐项签收：

| 验收维度 | 核心验证动作 | 放行标准 |
|---|---|---|
| 多租户隔离 | 构造双租户同 `thread_id`、同 `operation_key` 并发请求；交叉探针查不存在/他租户线程 | 跨租户一律返回统一 `404`；锁与审批零互相阻塞、零数据越权 |
| 0.1% 选择率检索 | 在 1,000 租户共享向量库压测单租户 `0.1%` 占比查询，对比 pre-filter 与 post-filter | `context_recall` 不发生塌缩；`search_emails` 稳态 `p95 < 1.0s` |
| 离线推理与工具链 | 断网容器启动 vLLM (`--reasoning-parser qwen3 --tool-call-parser hermes`) + TEI + `HF_HUB_OFFLINE=1` | 0 外网请求；流式 TTFB 无整段阻塞；工具调用 JSON 解析无退化 |
| 故障注入与幂等 | 在 `prepare_approval` 落盘前后及外部邮件超时窗口注入 `SIGKILL` / 丢包 / 并发 `/resume` | 外部写操作严格 `<= 1` 次；僵尸 Worker 被 `fencing_token` 拦截；`unknown` 正确进入对账 |
| 优雅停机与反代 | 压测 SSE 期间触发 K8s 滚动发布，同时验证 HTTP/2 Ingress 转发 | 0 条 `PROTOCOL_ERROR`；只读流正常吐出终态帧；审批交接无半写 checkpoint |
| 质量与安全门禁 | 执行全量离线回归（`scripts/offline_tests.py`）、路径沙箱测试（CWE-22）与 `scripts/check_agent_eval_gate.py` | 离线回归 `0 failed / 0 skipped`；EvalOps 门禁 `PASS` 且源码指纹对齐 |

