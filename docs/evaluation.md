# 评测口径、冻结实测明细与历史消融（V1–V7）

> **当前主评测门禁**：当前冻结版本的端到端评测结果以 105 题离线门禁报告为准，概览见 [README.md](../README.md#105-题端到端评测结果2026-12-19)，原始脱敏数据固化于 [data/eval_results/agent_eval.json](../data/eval_results/agent_eval.json)。本文先记录该 105 题批次的完整复现指纹、配置开关、失败归因与检索分阶段耗时；后半部分保留早期 30 题合成子集 V1–V7 检索消融数据，仅作历史参考。

---

## 0. 冻结版本 105 题端到端评测明细（2026-12-19）

### 代码指纹、语料与模型口径

- **代码提交与 SHA-256 指纹**：冻结提交 `44c8c2f`（离线门禁对 `agents/`、`api/`、`config/`、`core/`、`models/`、`scripts/`、`mcp_server.py` 与 `data/agent_testset.json` 做 LF 归一化校验）：
  - `source_sha256`：`d7be7372593b7b9f73376d17d00682d7e5e8f69221e06f65244bf96f2c620d67`
  - `dataset_sha256`：`0e3fac60ae81b5e6383e22a352ef419d5b484710f9da3d0e33815dd7f67d95b6`
  - `fingerprint_format`：`text-lf-v1`；`evaluation_contract_version`：`4`（105 题原卷未修改）
  - 语料与索引清单指纹：`corpus.sha256=1ff438ec31e72aaca35c38fbb5f6e9dffcf5f8e19b769eade646a7366107c346`、`index_manifest.sha256=bfb3594c0c0d1ef872bf91a0646ee125594744c9a0a3057be2f939bc3dd76557`
- **语料与本地索引**：`data/emails.json` 为 `5,000` 封合成邮件（日期覆盖 `2026-01-01` 至 `2026-04-28`，切分 `5,001` 个片段）；使用冻结代码重建 Chroma + SQLite FTS5 sidecar 索引（`generation=b2d26408f8ee4352b20fd5d22aad0551`，`active_index_manifest.checkpoint_metrics` 记录 `verify` 检查点累计 `99.21s`，其中 `model_load=40.68s`、`embedding=42.96s`、`write=11.59s`）。
- **参考时间**：`--reference-time 2026-04-29T12:00:00+08:00`（`evaluation_time_mode=time`）。
- **被测模型、Judge 同源性与门禁定位**：Agent 规划/回答模型与 `llm_binary_v2` 语义裁判均调用 `deepseek-v4-flash`（见 `agent_eval.json` 中的 `provenance.model` 与 `provenance.config.AGENT_PLANNER_MODEL`，以及 `scripts/run_agent_eval.py` 中的裁判调用）。**当前属于同模型自评**，存在同源打分偏好风险，且云端别名未锁定权重快照（`cloud_model_revision.status=unavailable`）；同时 `84/105`（`80.00%`）刚好压在 `80.00%` 门禁线上，`n=105` 单次运行 `95%` 置信区间约 `±7.7 pp`（Wilson `[71.4%, 86.5%]`），语料为合成邮件。因此**该套件定位为防回退工程门禁（Regression Gate），而非通用效果证明**；综合通过率 `task_success_rate` 同时受确定性执行契约门控（工具执行状态、期望工具覆盖、禁用工具零违规、步数上限与工具断言）。

### 生效配置开关（摘自 `agent_eval.json`）

- **模型与超时**：`DEEPSEEK_MODEL=deepseek-v4-flash`、`AGENT_PLANNER_MODEL=deepseek-v4-flash`、`DEEPSEEK_THINKING_MODE=disabled`、`LLM_VLLM_DISABLE_THINKING=false`、`LLM_TIMEOUT=60`、`LLM_MAX_RETRIES=2`、`EVAL_JUDGE_TIMEOUT_SECONDS=30.0`、`EVAL_JUDGE_CONTEXT_CHAR_LIMIT=24000`。
- **检索与重排**：`EMBEDDING_MODEL=BAAI/bge-m3`（`revision=5617a9f61b028005a4858fdac845db406aefb181`）、`CROSS_ENCODER_MODEL=BAAI/bge-reranker-v2-m3`、`EMBEDDING_DEVICE=auto`、`CROSS_ENCODER_DEVICE=auto`、`RERANKER_BACKEND=cross_encoder`、`ENABLE_BM25=true`、`ENABLE_RRF=true`、`ENABLE_RERANKER=true`、`ENABLE_QUERY_REWRITE=true`、`ENABLE_UNIFIED_QUERY_PLANNER=true`、`ENABLE_FUSED_REWRITE_FILTER=true`、`TOP_K=5`、`RERANK_TOP_N=3`。
- **Agent 预算与压缩**：`AGENT_MAX_STEPS=8`、`AGENT_MAX_TOOL_CALLS=12`、`AGENT_RUN_TIMEOUT=120.0`、`AGENT_CONTEXT_CHAR_LIMIT=60000`、`AGENT_TOOL_OUTPUT_LIMIT=8000`、`AGENT_MAX_TOKENS=4000`、`AGENT_MAX_REPEAT=2`、`CONTEXT_TOOL_COMPACTION_PRESSURE=0.6`、`AGENT_TOOL_BACKEND=local`、`MAIL_PROVIDER=simulated`。

### 失败归因与评分输入边界

- **105 题结果分布**（`summary` 与逐题统计一致）：`task_success_rate=80.00%`（`84/105`）、`tool_accuracy=88.57%`（`93/105`）、`forbidden_tool_violation_rate=0.00%`（`0/105`）、`max_steps_reached_rate=3.81%`（`4/105`）、`avg_steps=3.80`；精确 `failure_category` 分布为 `success=84`、`missing_expected_tool=12`、`max_steps=4`、`task_failed=2`、`tool_error=2`、`execution_contract_failed=1`。
- **评分成功率与输入上限**：`scoring_status=ok` 为 `105/105`（`0` 评分报错）；全部 105 题的 `judge_material()` 输入均严格压在 `<= 24,000` 字符预算内（`judge_input_chars` 最小值 `451`、中位数 `8,035`、最大值 `23,957`，位于 `gmail-002`）。
- **语义通过率与确定性契约差值**：`judge_success` 为 `90.48%`（`95/105`），与 `task_success_rate`（`84/105`）相差 `11` 题；该 `11` 题回答通过语义判断，但因未满足确定性执行契约被门控判否（`missing_expected_tool=5`、`max_steps=3`、`tool_error=2`、`execution_contract_failed=1`）。

### `search_emails` 分阶段耗时与硬件分布（`agent_eval.json` 实算）

本轮 `search_emails` 共调用 `209` 次，其中 `207` 次进入检索并记录 `search_metrics`（另有 `2` 次在检索前因参数校验报错：`search-008` `search_cursor_invalid`、`search-016` `invalid_date_hint`）。`core/retriever.py` 并发执行向量检索（`embed_ms`）与 SQLite FTS5（`fts_ms`），随后执行 Cross-Encoder 重排（`rerank_ms`）；以下分位按 `p50`=中位数、`p95`=nearest-rank 实算（括号内为剔除首题 `search-001` 冷加载后的 `n=206` 稳态）：

- 检索关键路径 `max(embed_ms, fts_ms) + rerank_ms`：`avg=558.7 ms` / `p50=472.6 ms` / `p95=672.1 ms` / `max=22,031.1 ms`（稳态 `avg=454.4 ms` / `p50=470.8 ms` / `p95=664.0 ms` / `max=763.7 ms`）
- `embed_ms`：`avg=275.5 ms` / `p50=215.4 ms` / `p95=307.8 ms` / `max=16,103.9 ms`（稳态 `avg=198.7 ms` / `p50=214.6 ms` / `p95=305.6 ms` / `max=416.5 ms`）
- `fts_ms`：`avg=27.1 ms` / `p50=18.7 ms` / `p95=39.9 ms` / `max=1,481.4 ms`（稳态 `avg=20.0 ms` / `p50=18.7 ms` / `p95=39.4 ms` / `max=61.6 ms`）
- `rerank_ms`：`avg=283.1 ms` / `p50=244.7 ms` / `p95=435.1 ms` / `max=5,927.1 ms`（稳态 `avg=255.7 ms` / `p50=244.4 ms` / `p95=434.3 ms` / `max=563.3 ms`）
- `rerank_pairs`：`p50=20` / `p95=30` / `max=30`（全部 `207` 次均满足 `rerank_limit <= 30` 上限）
- `rerank_device`：`cuda=198`、`cache=5`、`none=4`
- **端到端等待口径提示**：上述指标仅覆盖 `search_emails` 单次检索阶段，不含外层封装与多步 LLM 规划等待；按 `records[].model_usage.calls[].duration_ms` 实算（105 题共 `480` 次 LLM 调用，均值 `4.57` 次/题），单题累计 LLM 等待为 `avg=5.59s`（`5,588.7 ms`）、`p50=5.42s`（`5,421.0 ms`）、`p95=11.91s`（`11,906.0 ms`）、`max=22.00s`（`21,998.0 ms`）。

### 历史 30 题检索消融边界提示

- 2026-11-02 配对验收（`n=30` 合成子集，见 [docs/validation/2026-11-02/release-acceptance.md](validation/2026-11-02/release-acceptance.md)）记录了 V2 混检 `66.67%` → V7 Cross-Encoder 重排 `86.67%` 的检索召回变化；下文更早期的 V1–V7 30 题消融记录为 `61.67%` → `80.00%`。此类 `n=30` 合成子集消融不含多步工具规划与审批契约，不能代替上方 105 题端到端门禁指标。

---

## 历史存档：30 题合成子集 V1–V7 检索消融

> 这份文档后半部分记录 Email RAG Agent 早期的离线评测设计、V1-V7 消融数据，以及把"哪一版最好"翻译成"按业务目标如何取舍"的过程。

2026-09-10 核查：下述 V1–V7 是历史文件和历史结论，未在上下文优化后的版本重新跑真实模型。新增专项只验证确定性选材、来源和生命周期，语义摘要/候选质量待验收，不能把旧分数当本轮收益。见 [上下文优化说明](context-development-2026-09-10.md)。
>
> 简短版结论：在本数据集下，三个维度仍然体现出取舍关系。V7（BM25 + RRF + Cross-Encoder reranker）拿到最高 `answer_relevancy=0.9750` 和 `faithfulness=0.9267`，旧 LLM reranker V3 仍拿到最高 `context_precision=0.7147`。新增的 synthetic gold chunk `context_recall` 显示，V7 在同一批 30 题上从 V2 的 `0.6167` 提升到 `0.8000`。把指标、延迟和稳定性一起看，**默认推荐 V2（向量 + BM25 + RRF，`ENABLE_RERANKER=false`）**；当业务更重视高质量回答且能接受本地 rerank 成本时，再显式开启 V7。

---

## 1. 评测方法

### 三个维度

| 维度 | 含义 | 衡量谁 |
|---|---|---|
| `answer_relevancy` | 答案与问题的相关程度（1.0 = 完全切题） | **生成器** 是否答对题 |
| `faithfulness` | 答案是否完全有上下文依据（1.0 = 没幻觉） | **生成器** 是否凭空发挥 |
| `context_precision` | 检索片段中真正有用的比例（1.0 = 全部命中） | **检索器** 噪声多不多 |

三个维度衡量的是 RAG 流水线的不同部位，所以指标互相之间不会有"一个赢则其他都赢"的关系——这是后面"赢家分散"现象的根本原因。

### 自实现 vs 官方 ragas 包

没有用 `ragas` 官方包，原因有两个：

1. **推理模型不兼容**：项目用 DeepSeek `deepseek-v4-flash`（推理模型），输出 `reasoning_content` + `content` 双字段，max_tokens 不够时 `content` 为空但 `reasoning_content` 里实际包含了 JSON 评分。官方 ragas 包按 OpenAI 标准 schema 解析，识别不出这种情况，会判 LLM 调用失败。
2. **降级路径需要显式控制**：希望 LLM 打分失败时能确定性地降级到向量相似度打分（而不是直接返回 NaN），保证评测结果可复现。

实现见 `scripts/run_ragas_eval.py`：
- LLM 打分（主路径）：用 DeepSeek 给出三维度 0-1 分数，3 次重试，max_tokens=3000 给推理过程留足预算，content 为空时从 `reasoning_content` 兜底解析 JSON。
- 向量打分（降级路径）：用 bge-m3 嵌入算 query/answer/contexts 的余弦相似度，对应到三个维度。**降级是兜底，不是默认**——只有 LLM 三次都失败才走这条路。

### 补充确定性 recall

Phase 10 已补 `scripts/evaluate_context_recall.py`：它不再让 LLM 判断上下文是否有用，而是把每题的 `gold_chunk_ids` 和实际检索返回的 `chunk_id` 做集合匹配，得到确定性的 `mean_context_recall`、`chunk_hit_rate` 和 `perfect_recall_rate`。

当前 `data/gold_chunks.json` 是基于 synthetic testset 前 30 题的 gold baseline：每个来源邮件在当前 chunker 下对应单个 chunk（第 8 题是两个来源邮件，因此有两个 gold chunks）。它能用于比较 V2/V7 在同一语料上的召回覆盖，但还不能替代真实邮箱上的人工 gold 标注。

---

## 2. 测试集

- **来源**：`data/ragas_testset.json`，100 题
- **生成方式**：LLM 基于 5000 封合成邮件生成"问题 + 标准答案 + 引用邮件 ID"三元组（脚本 `scripts/generate_ragas_data.py`）
- **每版评测取前 30 题**（`--limit 30`）
- **方差较大是已知简化**：30 题样本下单题分数波动会被放大；正式上线前应跑全量 100 题 × 多次取均值

### 题目类型示例

```
Q1 OKR 回顾会议定于什么时间、在哪个地点举行？     → 单邮件查事实
根据 2025 年 12 月资金使用情况报告，市场部为什么能节省 20% 的预算？  → 单邮件查原因
周杰在代码审查中指出了 order-service 模块的哪三个主要问题？   → 单邮件查列表
```

100 题里以"单邮件可答"题型为主——这一点会反过来影响 reranker 的 ROI 判断（见第 4 节）。

---

## 3. 7 版配置 × 三指标 × 延迟

每版评测的具体源数据：`data/eval_results/V{1..7}.json`（含 30 条逐题记录）；汇总：`data/eval_results/comparison.json`。端到端延迟表目前来自 `data/eval_results/latency.json` 的 V1-V6 历史重跑；V7 已完成质量评测，Phase 8 已补 `scripts/measure_reranker_latency.py` 做 rerank-only benchmark 和 `core.reranker_policy` 做上线策略，但 V7 的正式端到端延迟仍需在真实模型环境补跑。确定性 recall 源数据为 `data/gold_chunks.json`，结果为 `data/eval_results/context_recall.json`。

| 版本 | BM25 | RRF | Reranker | Backend | Rewrite | answer_relevancy | faithfulness | context_precision | 端到端延迟 mean / p95（s） |
|---|---|---|---|---|---|---|---|---|---|
| V1 | ❌ | ❌ | ❌ | llm | ❌ | 0.8667 | 0.9233 | 0.5937 | 7.6 / 33.3 |
| **V2** | ✅ | ✅ | ❌ | llm | ❌ | 0.9567 | 0.9000 | 0.5713 | **8.7 / 14.4** |
| **V3** | ✅ | ✅ | ✅ | llm | ❌ | 0.9333 | 0.9017 | **0.7147** | 20.3 / 30.5 |
| V4 | ✅ | ✅ | ✅ | llm | ✅ | 0.9533 | 0.8783 | 0.6427 | 24.2 / 38.0 |
| V5 | ✅ | ❌ | ✅ | llm | ✅ | 0.9467 | 0.9083 | 0.6147 | 24.4 / 34.8 |
| V6 | ✅ | ✅ | ❌ | llm | ✅ | 0.9600 | 0.8967 | 0.6050 | 11.0 / 14.8 |
| **V7** | ✅ | ✅ | ✅ | cross_encoder | ❌ | **0.9750** | **0.9267** | 0.6103 | 端到端待补；rerank-only 已有脚本 |

> **延迟口径说明**：度量的是 **RAG 主链路** —— `query rewrite → filter 抽取 → hybrid_search → rerank → generate`，不包含 Coordinator 意图分类、Self-RAG 反思循环、SSE 前端渲染、HTTP 请求链路。数字是 **10 题/版** 跑出的 **trimmed mean**（去掉最高最低后均值，抗 API 抖动）和 **p95**，源数据 `data/eval_results/latency.json`，复现脚本 `scripts/measure_latency.py --limit 10`。**由于每版仅 10 题，p95 在该样本量下接近最大值**，主要用于观察尾部延迟风险，正式 benchmark 应跑 30+ 题让 p95 真正反映 95 分位。V1 p95 33s 是冷启动（首题模型加载）造成的离群点，trimmed mean 7.6s 是稳态。绝对值会随 DeepSeek API 抖动浮动 ±20%，但版本间相对差距稳定。Phase 8 新增的 `scripts/measure_reranker_latency.py` 只测 rerank step，用于隔离 V2/V3/V7 的重排成本；`--mock-cross-encoder` 只能作为 CI smoke，不可当成真实延迟数字发布。

### V2 / V7 deterministic context_recall

| Version | n | mean_context_recall | chunk_hit_rate | perfect_recall_rate |
|---|---:|---:|---:|---:|
| V2 | 30 | 0.6167 | 0.6333 | 0.6000 |
| V7 | 30 | **0.8000** | **0.8000** | **0.8000** |

这张表回答的是 RAGAS 三指标没有直接覆盖的问题：**检索到底有没有把应该召回的证据 chunk 找回来**。在当前 synthetic gold baseline 上，V7 相比 V2 的 `mean_context_recall` 绝对提升 `+0.1833`；这与 V7 在 `answer_relevancy / faithfulness` 上更高的结果方向一致。但它仍然是合成语料上的 30 题 baseline，真实邮箱场景要重新标注 gold chunks 后再下生产结论。

### 逐组件看：单个 delta 的方向并不稳定

很容易给每个组件配一个"单维度故事"——加 BM25+RRF 让某指标涨、加 reranker 让 precision 涨之类。但把这套消融**跑两次对比**就会发现：**单个组件对单个指标的影响方向，并不都稳定**。比如"加 query rewrite 对 faithfulness 是正还是负"，两次跑给出的方向就不一致。

能稳的只有两类信息：① **延迟差异**（旧 LLM reranker / rewrite 各引入一次 LLM 调用，这是确定的——见上表延迟列，LLM reranker 单组件就吃掉 ~12s；Cross-Encoder 已把 V7 的重排改成本地模型调用，Phase 8 已补 rerank-only benchmark harness，但正式端到端 latency 还要在真实模型环境补跑）；② **跨多次都成立的模式**（见 §4）。单个 RAGAS delta 的正负不要过度解读——n=30 + LLM 打分的方差足以翻转它。

---

## 4. 核心发现：没有"全场最优"，但要小心噪声

### 稳健的发现：没有单一全场最优

把 4 个组件全打开（V4）本以为能"三维全赢"，实际不是；接入 Cross-Encoder 后，V7 拿到 `answer_relevancy` 和 `faithfulness` 双高，但 `context_precision` 仍低于旧 LLM reranker V3。更稳的结论是：**没有一个版本同时统治回答质量、上下文干净度、延迟和稳定性**。

| | relevancy 最优 | faithfulness 最优 | context_precision 最优 |
|---|:---:|:---:|:---:|
| 旧 V1-V6 重跑 | V6 | V1 | V3 |
| 新增 V7 后 | V7 | V7 | V3 |

所以这里能下的稳健结论不是"哪个版本永远第一"，而是**组件之间存在 trade-off**：Cross-Encoder 更利于回答相关性和有据性；旧 LLM reranker 在这组样本上更利于 top-K 干净度；默认链路还要把延迟和失败面算进去。

### 为什么具体排名会变：评测本身有噪声

数字是单次、每版 30 题、LLM 当裁判跑出来的。n=30 是小样本，LLM 打分本身也有波动——两者叠加，足以让版本间 ±0.05~0.1 的差异翻转。**所以本文所有 RAGAS 数字都应当作"有噪声的估计"，4 位小数不代表 4 位精度。** 要更稳的结论需要加大题量（→100）并多次取均值。

### 方向性观察（趋势可参考，精确数值不必较真）

- **reranker：拿精度、但有不同 backend 取舍**。V2→V3 加旧 LLM reranker，`context_precision` 上升到 0.7147，但代价是额外 LLM 延迟和评分方差；V7 改为 Cross-Encoder 后，`answer_relevancy` 和 `faithfulness` 最高，`context_precision` 比 V2 提升但低于 V3。正确结论不是"某个 reranker 全赢"，而是按业务目标在 top-K 干净度、回答质量、延迟和稳定性之间取舍。
- **query rewrite：在规整的合成数据上 ROI 不明显**。加 rewrite 对三个指标互有增减、不构成稳定净增益。合成 testset 口语化程度低，改写能补的信息有限；真实邮箱（口语化、跨邮件）上 rewrite 价值可能不同。

---

## 5. 业务选型

把"赢家分散"翻译成业务取舍——下面的推荐结合**指标梯队 + 延迟**给出，不依赖某一版精确排第几（精确排名有噪声）：

| 业务关心什么 | 推荐版本 | 理由 |
|---|---|---|
| 答案切题（客服 FAQ、邮件查询、对话式查询） | **V2 默认 / V7 高质量模式** | V7 relevancy 最高；但默认链路仍优先 V2，因为 `ENABLE_RERANKER=false` 延迟最低、稳定性最好。质量优先且能接受本地 rerank 成本时再开 V7 |
| top-K 精确（人工复核场景，每条都要看） | V3 作为高 precision 对照 / V7 作为工程化重排 | V3 的 `context_precision=0.7147` 最高，但依赖额外 LLM scorer；V7 更确定、更适合产品化重排，但本次 precision 未超过 V3 |
| 答案有据（合规、审计） | V7 或 V2，看延迟预算 | V7 faithfulness 最高；如果业务不接受 rerank 成本，V2 仍是低延迟默认路径 |

### 默认上线选 V2

V2 的理由不靠"它精确排第一"，而靠两个**够稳的**事实：① 不带 reranker/rewrite，链路最短、失败面最小；② 历史 latency benchmark 中 mean 8.7s，是当前有正式延迟数据的最低延迟路径之一。V7 已证明 Cross-Encoder 在质量上值得接入；Phase 8 进一步把选择逻辑沉淀成 `choose_reranker_policy()`：默认对话/低延迟预算选 V2，质量优先选 V7，高 precision 且允许额外 LLM scorer 时才把 V3 当对照。组件不是越多越好。

V6（V4 去掉 reranker）也值得记一下：延迟 mean 11s，跟 V2 几乎平齐，三维指标也都接近——说明 reranker 那 ~12s 是 V3/V4 延迟的主要来源。

---

## 6. 已知局限

1. **30 题样本，方差较大**：正式 benchmark 应跑 100 题 × 3 次取均值。当前数据足以揭示"赢家分散"这个**模式**，但版本间精确排名会随重跑变动（§4 给了两次跑的对比），不要把单次排名当定论。
2. **合成数据偏向"单邮件可答"**：testset 由 LLM 基于单封邮件生成 QA 对，跨邮件多跳推理题占比低。这是 rewrite 在合成数据上 ROI 偏低的可能原因之一；Phase 9 已补 Gmail read-only 增量同步，下一步要在个人/脱敏真实邮箱上验证这个结论是否反转。
3. **context_recall 已有 synthetic baseline，但仍缺真实邮箱 gold 标注**：Phase 10 新增 `scripts/evaluate_context_recall.py`、`data/gold_chunks.json` 和 `data/eval_results/context_recall.json`，已经能基于 `gold_chunk_ids` 计算 deterministic `context_recall` / hit rate / perfect recall。当前结果只证明在 synthetic testset 上 V7 的召回覆盖更好；个人/脱敏真实邮箱仍需单独标注正式 gold chunk 文件。
4. **Cross-Encoder benchmark 已有 harness，但正式数字未补齐**：旧 LLM reranker 的延迟和方差问题已经通过 V7 的 `RERANKER_BACKEND=cross_encoder` 路径缓解；Phase 8 增加了 `scripts/measure_reranker_latency.py` 隔离测 V2/V3/V7 的 rerank step，并把上线策略写进 `core.reranker_policy`。下一步要在真实模型环境跑 30+ 题 × 多轮 latency，并结合 Phase 10 的真实邮箱 gold chunk recall 再决定是否默认开启 reranker。
5. **延迟样本仍偏小**：当前数字是 10 题/版的 trimmed mean + p95，足以做相对排序；正式上线前应跑 30+ 题 × 多次取均值，并在不同时段重复以观测 API 抖动方差。源数据 `data/eval_results/latency.json`，复现 `python scripts/measure_latency.py --limit 10`。

---

## 7. 复现实验

```bash
# 跑全部 7 版（默认 30 题 × 7 版，含 LLM reranker 和 Cross-Encoder 版本）
python scripts/run_ragas_eval.py

# 只跑指定版本
python scripts/run_ragas_eval.py --versions V1,V2,V7 --limit 30

# 端到端延迟：默认 V1-V7；发布数字前建议 limit>=30 且多轮
python scripts/measure_latency.py --limit 10

# Phase 8：只测 rerank step，隔离 V2/V3/V7 重排成本
python scripts/measure_reranker_latency.py --versions V2,V7 --limit 30 --runs 3

# Phase 10：先生成 gold chunk 标注模板，再填写 gold_chunk_ids
python scripts/evaluate_context_recall.py --init-template --gold data/gold_chunks.json --limit 30

# 基于 gold_chunk_ids 计算确定性 context_recall
python scripts/evaluate_context_recall.py --gold data/gold_chunks.json --versions V2,V7

# 输出
data/eval_results/V{1..7}.json     # 每版逐题记录（含 answer / contexts）
data/eval_results/comparison.json  # 三维度均值汇总
data/eval_results/reranker_latency.json  # Phase 8 rerank-only latency
data/gold_chunks.json              # Phase 10 synthetic gold chunk labels
data/eval_results/context_recall.json    # Phase 10 gold chunk recall
```

评测脚本会自动应用每版的 `ENABLE_*` flag、重置 reranker 熔断器（避免上一版的失败计数泄漏到下一版，详见 [`docs/technical_retrospective.md`](technical_retrospective.md) §4）、把 LLM 打分失败的样本降级到向量相似度。

---

## 8. V7：Cross-Encoder Reranker 更新

### 为什么新增 V7

V1-V6 里的 `ENABLE_RERANKER=true` 使用的是 LLM scorer：把多个候选 chunk 拼成 prompt，让 DeepSeek 输出 `{"scores": [...]}`。这个方案能做语义重排，但工程上有三个问题：

1. **延迟高**：每次 rerank 都多一次 LLM 调用，V3/V4/V5 的端到端耗时明显高于 V2/V6。
2. **方差高**：LLM scorer 受输出格式、reasoning token、API 抖动影响，虽然已有 JSON 兜底和熔断，但仍不是检索链路里最稳定的部件。
3. **成本不适合默认路径**：默认对话路径更需要稳定低延迟；重排如果要常开，更适合本地 Cross-Encoder。

V7 保留 V2 的 `BM25 + RRF` 基线，只把 reranker backend 切到 `cross_encoder`，用于隔离观察 Cross-Encoder 的贡献。

### V1-V7 最新 30 题结果

| Version | BM25 | RRF | Reranker | Backend | Rewrite | answer_relevancy | faithfulness | context_precision |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| V1 | false | false | false | llm | false | 0.8667 | 0.9233 | 0.5937 |
| V2 | true | true | false | llm | false | 0.9567 | 0.9000 | 0.5713 |
| V3 | true | true | true | llm | false | 0.9333 | 0.9017 | **0.7147** |
| V4 | true | true | true | llm | true | 0.9533 | 0.8783 | 0.6427 |
| V5 | true | false | true | llm | true | 0.9467 | 0.9083 | 0.6147 |
| V6 | true | true | false | llm | true | 0.9600 | 0.8967 | 0.6050 |
| V7 | true | true | true | cross_encoder | false | **0.9750** | **0.9267** | 0.6103 |

### 解读

- V7 在本次 30 题重跑里拿到最高 `answer_relevancy` 和 `faithfulness`，说明 Cross-Encoder 把更适合生成回答的 chunk 推到了前面。
- `context_precision` 从 V2 的 0.5713 提升到 0.6103，但没有超过旧 LLM reranker V3 的 0.7147。不能简单归纳为“Cross-Encoder 全面超越”，更准确的结论是：**Cross-Encoder 让重排从 LLM 调用变成本地确定性模型调用，提升了回答相关性和有据性，同时把成本/稳定性拉回可控范围；如果业务目标是人工复核 top-K 干净度，旧 V3 仍是一个高精度对照组。**
- 本次 V7 运行时发现 `HF_ENDPOINT=https://hf-mirror.com` 对 `BAAI/bge-reranker-v2-m3` 拉取不稳定；正式复现命令使用 `HF_ENDPOINT=https://huggingface.co`，并已把 `.env.example` 更新为官方端点优先。

### Phase 8：Reranker benchmark 与 serving policy

V7 证明质量收益后，Phase 8 补的是工程化闭环：不是直接把 Cross-Encoder 默认打开，而是先把"什么时候开"和"开了要付多少 rerank 成本"做成可验证对象。

- `scripts/measure_reranker_latency.py`：只测 `core.reranker.rerank()`，把 generation 和 DeepSeek 回答耗时排除出去；支持 V2（无 rerank）、V3（LLM scorer）和 V7（Cross-Encoder）对比。
- `core.reranker_policy.choose_reranker_policy()`：把当前评测结论固化为 serving 决策。默认 conversation / 低延迟预算走 V2；quality / faithfulness / relevancy 走 V7；precision 场景默认走 V7，只有 `allow_llm_reranker=true` 时才把 V3 当高 precision 对照。
- `--mock-cross-encoder`：用于 CI smoke，确保脚本入口、candidate 构造、summary 计算和输出 JSON 都能跑通；这类 mock 结果不能写进正式 benchmark 表。

### Phase 9 / 10：真实邮箱与 context_recall

Phase 9 补了 Gmail read-only ingestion：`agents/gmail_readonly.py` 只使用 `gmail.readonly` scope，把 Gmail message 的 MIME payload 解析为项目现有 `Email` schema；`scripts/sync_gmail_readonly.py` 用本地 `seen_message_ids` 做增量同步，输出到 gitignored 的 `data/real_emails/`，可选 `--index` 复用现有清洗、切分和 embedding 链路。

Phase 10 补了 deterministic retrieval recall：`scripts/evaluate_context_recall.py --init-template` 从 testset 生成 gold chunk 标注模板；填入 `gold_chunk_ids` 后，脚本可对 V2/V7 等版本计算：

- `mean_context_recall`：每题召回到的 gold chunk 比例均值。
- `chunk_hit_rate`：至少命中一个 gold chunk 的问题占比。
- `perfect_recall_rate`：全部 gold chunks 都被召回的问题占比。

本次已在 synthetic testset 前 30 题上补齐 `data/gold_chunks.json` 并重跑 V2/V7：

| Version | n | mean_context_recall | chunk_hit_rate | perfect_recall_rate |
|---|---:|---:|---:|---:|
| V2 | 30 | 0.6167 | 0.6333 | 0.6000 |
| V7 | 30 | **0.8000** | **0.8000** | **0.8000** |

这部分不会取代 RAGAS-style 三指标，而是补上"检索是否真的覆盖了应召回证据"这个确定性维度。下一步要把同样流程迁移到 Gmail read-only 同步后的个人/脱敏真实邮箱，重新做人工 gold chunk 标注。

复现：

```powershell
$env:HF_ENDPOINT='https://huggingface.co'
.\.venv\Scripts\python.exe scripts\run_ragas_eval.py --versions V7 --limit 30 --output data\eval_results\comparison_v7.json
.\.venv\Scripts\python.exe scripts\measure_reranker_latency.py --versions V2,V7 --limit 30 --runs 3
```

正式汇总文件：

- `data/eval_results/V7.json`
- `data/eval_results/comparison.json`
- `data/gold_chunks.json`
- `data/eval_results/context_recall.json`
