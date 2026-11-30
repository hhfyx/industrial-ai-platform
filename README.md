# industrial-ai-platform

**一个从"调模型"长到"能查、能引、能拒答、能对账"的文档知识库平台。**

![演示：上传 → 索引 → 流式问答 → 中断](docs/demo/streaming_summary.gif)

> **本仓库有两个项目**（同一套工程底座：统一错误体 / request_id 贯穿 / 契约冻结纪律；部署独立）：
>
> | | 入口 | README |
> | --- | --- | --- |
> | **项目二：文档知识库 RAG 平台**（本文件） | `app/ui/streamlit_app.py` · `POST /api/v1/*` | 就在这里 |
> | **项目一：缺陷图像生成服务**（SD+LoRA · FastAPI 异步队列） | `POST /api/v1/generate*` | [docs/README-generator.md](docs/README-generator.md) |
> | **数字台账**（每个数字的 n/口径/复现命令） | —— | [docs/w14-number-ledger.md](docs/w14-number-ledger.md) |
> | **部署变体口径**（哪版数字对应哪版系统） | —— | [docs/deploy-variant.md](docs/deploy-variant.md) |

> ### 关于 `industrial` 这个名字（**必读**）
>
> 项目叫 `industrial-ai-platform`，但**当前语料里没有工业文档** ——
> 全库 26 份 md 都是本项目的技术文档。
>
> 实测：`景深` / `光通量` / `背光` / `同轴` 这四个词在语料里**唯一出现的地方就是本段声明**
> —— 这是个自指：我在文档里说它们不存在，于是它们出现了 2 次。
> **去掉这段自指后，实质出现次数是 0。**
>
> **两个选择，我选了第二个：**
>
> 1. 补 2~3 份真实工业文档（公开设备手册）—— 但那样 W5/W6 的全部评测数字要重跑
> 2. **改叙事**：这是「技术文档知识库」，工业背景放在"我知道真实工业文档长什么样"层面
>
> 现名保留是为了不改动仓库路径，但**所有对外表述按第 2 条走**。
> 面试时正确的说法是："这是技术文档 RAG 平台；我做过工业场景的需求调研，
> 知道那类文档的特点（型号密集、表格多、术语专业），也知道**这套参数搬到工业语料上
> 需要重测**。" —— 不要说"这是个工业知识库"。

四块能力，都是同一条流水线上的前后段：

| 能力 | 入口 | 一句话 |
| --- | --- | --- |
| **知识库问答**（主交付） | `app/ui/streamlit_app.py` | 上传文档 → 检索 → **答案带 `[n]` 引用** → 点开看原文高亮；**多轮对话（W8）：指代消解改写 + 会话持久化** |
| 结构化抽取 | `POST /api/v1/extract` | 抽不到就是 `null`，永不编造（有原文回指校验） |
| 超长文档摘要 | `POST /api/v1/summarize/stream` | map-reduce + 流式，50 页 ≈ 1 秒索引 |
| 流式对话 | `POST /api/v1/chat/stream` | SSE 逐字，TTFT 有口径 |
| **缺陷图像生成**（项目一） | `POST /api/v1/generate/async` | SD+LoRA · 异步队列 · 单 worker 保护 GPU —— 见 [README-generator](docs/README-generator.md) |

重点不在"调通几个接口"，而在四件能拿证据说话的事：

- **接口不变、实现可换**：同一份 `v1` 契约，底下从正则换成真实模型（再换成
  JSON Schema 强约束 + 校验回灌），`tests/test_api.py` **一行未改**。
- **测试能离线跑绿**：**1047 个测试，拔掉网线也全绿** —— 这是"实现真的可替换"
  无法伪造的证据。
- **延迟拆开打点**：一次问答拆成 **五段**（编码 / 向量 / BM25 / 精排 / 压缩）。
  W6 实测：精排占检索全链路 **98.2%**，向量只占 0.7%。
- **知道它哪里不好**：见 [v1 已知问题](#v1-已知问题)。**这一节比效果数字重要。**

| 项目 | 值 |
| --- | --- |
| 端点 | `extract` · `extract/stream` · `chat/stream` · `summarize/stream` · `generate`（项目一） |
| Web UI | Streamlit（`:8501`）· [公网 demo](https://industrial-ai-platform-9mxgvsbziodwgcqxnepcwm.streamlit.app)（免费层**自动降级**为字面检索，见 [deploy-notes](docs/deploy-notes.md)） |
| 核心契约 | `POST /api/v1/extract`，`v1.1`（冻结；新增可选字段 `degraded`） |
| 测试 | **1386 个，全离线**（拔网线也全绿；实测于 2026-11-14） |
| 服务化 | 双容器 compose · 鉴权（X-API-Key）· 双层令牌桶限流 · 三层缓存 · nginx 反代（W12） |
| 可观测 | trace 三级（12 span/请求）· usage_ledger 成本对账 · 4 条告警规则（阈值全部有实测出处）· 看板下钻（W13） |
| MCP | 自写 Server + 逐帧 client · 五道闸路径安全（5 条攻击全拒）· 任何 MCP Host 可接入（W13） |
| 检索 | bge-small-zh（512 维）· ChromaDB · cosine · **可选：BM25 / RRF 融合 / Cross-Encoder 精排 / 上下文压缩（四层全部默认关闭，理由见下）** |
| **W8 新增：引用完整性** | 答案编号双向校验（越界重答一次→仍越界标 degraded）· 上下文去重（chunk_id + overlap 近重复，带计数）· 编号重排无空洞 |
| **W8 新增：会话持久化** | sessions/turns 两表 sqlite · UI 刷新按 session_id 恢复 · turns 列与 message dict 零转换 |
| 运行时 | Python 3.11 + uvicorn + Streamlit，非 root（uid 10001） |
| 当前版本 | **v1.5.0**（W13：可观测 + MCP；W14：投递周，只组织不改代码） |

---

### 📊 评测结果摘要（W7 全量 · 2026-12-05）

> 120 条黄金评测集（80 事实 + 20 多跳 + 20 拒答），与调参集物理隔离 + 机器门禁。
> 完整报告：[docs/evaluation.md](docs/evaluation.md)（含口径、CI、复现命令）；
> 数字总台账：[docs/w14-number-ledger.md](docs/w14-number-ledger.md)。

| 指标 | 值 | 口径 |
| --- | ---: | --- |
| **Recall@5** | **56.0%** | 100 条可答题，任一锚点进 top5 |
| Recall@5（fact / 多跳） | 66.2% / 15.0% | 按题型拆分 |
| MRR / NDCG@5 | 0.427 / 0.509 | 冻结口径 metrics@2026-11-30 |
| 端到端答案得分 | **0.655** | 100 条走完整链路，LLM judge 三档判定 |
| 拒答三分类 | 正确拒 6/20 · 误拒 12 · 幻觉 14 | 阈值 0.575（已知偏松，见报告 §二） |
| judge 校准 | 人工一致率 **30/30** | 异家族模型（生成 glm-5.3 / judge deepseek-flash） |
| 失败归因 | 检索未召回 53% · 多跳 22% · 生成 16% · 术语 9% | 32 条失败逐条归因 |

**一句话解读**：答对率随检索层单调下降（gold 进 top5 时 67% → 不在 top20 时 15%）
——检索质量决定生成上限；四层链路里只有精排有量级收益（+17.5pp）但 CPU 延迟
不可接受（×147），三层全部默认关闭的理由是实测出来的，不是省事。

> **当前状态（v0.6.0）**：检索层四层全部实现并实测，**四配置消融的结论是三层全部不进链路**
> （见 [ablation-four.md](docs/ablation-four.md)）。
> **✅ P0 已全部清零**：
> ① 真模型问答路径跑通（W6 周日），本机 20 题正确率 **75%**、幻觉引用 0 个
> ② **线上链接已创建并跑通全链路（2026-11-04）**：
> [`industrial-ai-platform…streamlit.app`](https://industrial-ai-platform-9mxgvsbziodwgcqxnepcwm.streamlit.app)
> —— 上传、索引、检索、流式、引用、拒答全部实测，见 [deploy-notes.md §线上验证结果](docs/deploy-notes.md)。
>
> **线上能力的诚实边界**：免费层无 torch → 降级为 `hashing`（字面检索）。
> 本机那 **75% 是 bge 的成绩，不能直接标到线上**。
> 线上在"问题用词与原文一致"时答得准，换说法就可能答不出 ——
> 这是能力边界，不是隐藏缺陷，详见 [deploy-notes.md §检索质量](docs/deploy-notes.md)。

---

## 这个项目解决什么

### ① 知识库问答（主交付）

```powershell
uv run streamlit run app/ui/streamlit_app.py     # http://localhost:8501
```

上传 PDF/DOCX/Markdown → 点索引（三阶段进度条 + 四段耗时）→ 提问 →
逐字出字 → 展开「参考来源」看原文（**依据句高亮**）。

答案里的每个 `[n]` 都能追溯到 `文件名 + 页码`；引用了不存在的编号会**显式告警**
（"编号 [9] 不在检索结果里"），因为那是模型在编。

### ② 结构化抽取

把一段非结构化文本（合同、工单、简历）按调用方指定的字段抽成结构化数据：

```http
POST /api/v1/extract
{"text": "合同编号：HT-2026-001，甲方：张三，签订日期：2026-10-20", "fields": ["合同编号", "甲方"]}
```

```json
{"request_id": "…", "data": {"合同编号": "HT-2026-001", "甲方": "张三"}, "confidence": 1.0, "elapsed_ms": 101}
```

三个设计取向：

1. **抽不到就是 `null`，永不编造。** 不只写在 prompt 里，`LlmExtractor._ground_value`
   会做**原文回指校验**：模型给出的值必须在正文里能找到依据，否则丢弃为 `null`。
2. **所有非 2xx 是同一个 4 字段形状**（`code` / `message` / `request_id` / `details`）。
3. **实现可换，契约冻死。** `docs/api-spec.md` 是唯一不能动的东西。

---

## 架构

```
┌─────────────────────────────────────────────────────────────────────┐
│  Web UI（Streamlit，:8501）    app/ui/                               │
│    streamlit_app.py   上传 / 索引 / 流式 / 参考来源展开               │
│    evidence.py        LCS 定位依据句 → 原文高亮（不是整段糊出来）      │
└────────────────────────────┬────────────────────────────────────────┘
                             │ 只用四个装配点：get_embedder / get_store
                             │                Indexer / QAEngine
┌────────────────────────────▼────────────────────────────────────────┐
│  RAG 编排（无 fastapi、无 streamlit）        app/rag/                │
│                                                                     │
│   ① 索引段（离线，一次）                                             │
│       loaders/   PDF 逐页 → Document(page)                          │
│                  ├ pdfplumber 表格 → Markdown（不进文字流）          │
│                  ├ docx/markdown 标题层级进 metadata                 │
│                  └ clean.py 四类噪声四种判据（不许改写正文）          │
│       splitters/ 中文分隔符优先级（。！？；，），只合并完整原子片                        │
      chunking/  **切分策略层**（三选一，工厂装配）                             │
                 recursive（默认）· heading（按标题层级）                   │
                 · semantic（句向量断点，需 embedder）                    │
                 ＋ quality.py 半句率 · boundaries.py 边界修复           │
│       embedding/ bge-small-zh 512 维（或 hashing 降级）              │
│                  vector.py 归一化 + 余弦（全链路唯一相似度入口）      │
│       stores/    Chroma 持久化 / 内存（同 Protocol）                 │
│       bm25/      字面检索（jieba 分词 + 领域词典 + IDF 加权）        │
│                   **与向量并列的另一条路**，不替换它（见 docs/bm25.md）│
│                   fusion.py：RRF / 加权融合（归一化按 query 内部做） │
│                   ⚠ 八组对照全部 p>0.05，**基线仍是纯向量**（见        │
│                     docs/hybrid-retrieval.md）                       │
│                   rerank.py：Cross-Encoder 精排（bge-reranker-v2-m3）│
│                   ⚠ **CPU 上 Top20 要 8.9 s、Top50 要 16.4 s**        │
│                     → 精排不进在线链路（见 docs/reranker.md）          │
│                   ⚠ 召回天花板：纯向量 R@20=50% / 混合 RRF=62.5%      │
│                     → **主瓶颈在召回层**（见 docs/rerank-pipeline.md）│
│                   compress.py：句子级上下文压缩                      │
│                     ⚠ **已实现但不启用**：预算只用掉 17.7%            │
│                       （见 docs/context-compression.md）              │
│                                                                     │
│   ② 检索段（每次）   **四段流水线（三层可选，默认只开第一段）**       │
│                      query→向量→cosine→TopK → 阈值闸门                │
│                      ├ ② 多路召回  向量 ∥ BM25（RRF 融合）  ❌ 默认关  │
│                      ├ ③ 精排      Cross-Encoder             ❌ 默认关 │
│                      └ ④ 压缩      句子级（只改 prompt 文本）❌ 默认关 │
│                                                                     │
│      ⚠ **四配置消融的结论：三层全关**（见 docs/ablation-four.md）     │
│        Recall@5：40.0% → 35.0% → 50.0% → 50.0%（+混合/−精排/+压缩）   │
│        精排 +15pp 但 p=0.0703 未达显著，且 P50 延迟 138ms → 16781ms    │
│        混合 −5.0pp（它的价值在候选广度，不在 top5）                    │
│        压缩零 Recall 收益，且预算只用掉 17.7%                          │
│                                                                     │
│   ③ 生成段（每次）   拼上下文[1][2]… → 流式调模型 → 解析[n] → 引用    │
│                     query.py  QATiming：embed/search/bm25/rerank/     │
│                               compress/context/ttft（W6 周日加三段）  │
└────────────────────────────┬────────────────────────────────────────┘
                             │  ExtractorDep / get_llm_client
┌────────────────────────────▼────────────────────────────────────────┐
│  API 层（FastAPI，:8000）                   app/api/v1/ · app/core/   │
│    extract.py     结构化抽取（v1 契约，冻结）                        │
│    stream.py      抽取流式（SSE，event: end）                        │
│    chat.py        聊天流式（SSE，[DONE]）                            │
│    summarize.py   文档摘要流式（上传 + SSE）                          │
│                                                                     │
│    core/     deps.py（Extractor Protocol + 回退）· config.py          │
│              errors.py（统一错误体）· sse.py（断开即停）              │
│    core/llm/ client.py 进程级单例 · streaming.py TTFT 口径            │
│              retry.py 指数退避 · structured.py 校验回灌 ≤2 轮         │
│                                                                     │
│    services/ llm_extractor.py（默认）· extractor.py（规则兜底）        │
│    prompts/  {qa,summarize,classify,extract}/vN.jinja2 + 硬编码检查
────────────────────────────────────────────────────────────────
 评测层（不调 LLM，纯距离）        eval/ + scripts/
   questions-50.jsonl  50 条（30 事实 + 10 多跳 + 10 拒答）
   run_retrieval_eval  一次出 Recall@k / MRR / 拒答准确率
   tasks.py            一条命令：python -X utf8 scripts/tasks.py
                        eval-retrieval │ build-bm25 │ bm25-compare   │
└─────────────────────────────────────────────────────────────────┘

  ★ W9 新增：Agent 层（质检域 · ReAct 循环）      app/core/llm/
    react_loop.py      Thought→Action→Observation 循环
                       三保险丝：max_steps=12 / 单步超时(模型45s·工具10s)
                       / 重复调用全局计数（2 次警告 3 次熔断）
  ★ W10 新增：LangGraph 图版（同一行为，声明式载体）  app/core/llm/
    agent_graph.py     model_step↔tools 回环图 + 纯函数路由
                       checkpointer 可插拔 · interrupt 人机中断 · 六种停止原因同语义
    scripts/run_eval_agent_graph.py   同一 10 任务判据的图版 harness
    scripts/query_graph_state.py      图执行进度查询（W12 服务化接口）
    eval_tasks.py + scripts/run_eval_agent.py
                       10 任务判据先写 → 轨迹 JSON → 基线数字 → 归因表

  ★ W11 新增：可靠性层（错误契约 · 重试降级 · 防跑偏 · 预算）  app/core/llm/
    error_contract.py  五类错误分类：{ok, error_type, message, hint,
                       retryable, retry_after}。retryable 由**代码**判定
                       ——模型对"刚发生的超时"没有元信息，只能按语气猜
    recovery.py        重试/降级矩阵：每类定「谁恢复、几次、用尽后怎么办」
                       + 降级载荷 {answer, missing, degraded, reason}
    guardrails.py      三道防跑偏（默认全关，可独立开关）：
                       任务分解校验（执行前）/ 中间结果自检（纯规则）/
                       语义等价判重（纯字符串）。后两道零 token
    budget.py          三道上限（token/步数/墙钟）+ 三条早停 + 优雅退出
    tasks_20.py        20 任务集（10 回归 + 10 新增，判据 01-01 冻结）
    scripts/run_eval_20.py     20 任务全量 harness
    scripts/analyze_round.py   六项指标 + 两张归因表 + 编造核查
    scripts/compare_rounds.py  配对胜负 + 边际收益
    eval/agent/tasks-20.jsonl  冻结的判据数据集（20 行）

  ★ W13 新增：观测层（三级 trace · 指标 · 告警）   app/core/
    tracing.py         trace→span→generation 三级模型；trace_id=request_id；
                       contextvars 贯穿 + 后台线程落盘 JSONL/SQLite +
                       采样（错误 100%）；12 个 span 覆盖 HTTP/检索/LLM/Agent
    metrics.py         唯一成本公式（2/8 元每百万）+ usage_ledger 逐笔直录
                       （对账锚点，只 INSERT）+ metrics_hourly 聚合 +
                       reconcile 对账（>5% 报三类漏记 signature）
    alerts.py          4 条规则（P95/错误率/重试占比/日成本），阈值全部
                       取自 W12 拐点（docs/alert-thresholds.md）；静默期 + 恢复
    middleware.py      X-Trace-Id 响应头 + chaos 注入层（演练用，默认关）
    /metrics/cost      对账视图；/metrics/hourly 小时聚合（看板数据源）
    app/ui/observability_board.py
                       四块看板 + 聚合→trace→span 下钻（docs/observability.md）

  ★ W13 新增：MCP 层（能力以标准协议发布）        scripts/
    mcp_min_server.py  最小 Server（协议探针：hello/ping/add）
    mcp_handwritten_client.py  手写逐帧 client（原始 JSON-RPC 留档）
    mcp_fs_server.py   文件系统 Server：4 工具 + fs:// 资源 + 总结模板；
                       五道闸路径安全（resolve 后白名单校验，防 ../ 与
                       符号链接逃逸）；写能力默认禁用（.mcp-writable 标记）
    docs/mcp-server.md 原始帧留档 + Host/Client/Server 分工 + MCP vs FC 对比表
```

### Agent 层基线（W9 · 10 任务 · trae/qwen-3.5）

![Agent 演示：一个任务从提问到判定到报告到通知（轨迹重演，约 21 秒循环）](docs/agent-demo.gif)

| 指标 | 值 | 说明 |
| --- | --- | --- |
| 判据成功率 | **9/10 (90%)** | 判据先写跑后不改；唯一 × 是判据误伤（诚实拒绝被记为编造） |
| 平均步数 | 2.4–2.6 | simple 2 步 · complex 4–5 步 |
| 平均 token | 7.1k–8.1k | observation 800 字有界包装压住乘法项 |
| 平均延迟 | 12.8–14.9s | 每步一次模型调用，复杂任务 26–41s |
| 工具错误率 | 11–14% | 其中模型参数错 **0**（白名单+Pydantic 拦截）；其余为环境性失败 |

### W10：手写循环 → LangGraph（同判据对照，迁移 token 成本实测为 0）

| | W9 手写循环 | W10 LangGraph 图版 |
| --- | --- | --- |
| 判据成功率 | 90% | **90%**（三轮一致，同判据同任务） |
| 平均 token | 8072 | 7455（-7.7%，纯行为波动，图零额外调用） |
| 持久化/恢复 | 自写账本 + 自定义状态机 | checkpointer + thread_id，硬杀后精确续跑 |
| 人机中断 | 无（要自建） | `interrupt()`/`Command(resume)`，重执行语义见架构文档 |
| 进度查询 | print 日志 | `query_progress()`：当前节点/步数/是否等待人工/部分结果 |

### W11：可靠性层 —— 加机制有没有把好事弄坏

![可靠性演示：注入超时 → 代码退避重试 → 仍失败 → 结构化降级（约 30 秒循环）](docs/agent-reliability.gif)

| 指标 | 值 | 说明 |
| --- | --- | --- |
| 20 任务成功率 | **70%–100% 区间**（5 轮）| 最好一轮 20/20；**不能写"100%"** —— 那是 5 轮里的最高值 |
| 每任务跨轮 | 12 稳定通过 / **0 稳定失败** / 8 波动 | T7 只过 1/5：任务定义模糊，非能力不足 |
| W10 回归子集 | **9/10，与基线持平** | 那个 × 是 T10 已知判据误伤 |
| 编造型失败 | **0 例** | 6 个不可完成任务 × 5 轮；口径 = 数值在成功工具返回里无出处 |
| 降级率 | ~10%（10k 预算档）| 换预算档会变；早停这一轮一次都没触发 |
| 两条增量约束成本 | +586 token/任务（+10.4%）| 换回 2 个任务；预算与早停省回 **0** |
| 预算拐点 | **10k**（6 任务 × 3 档）| 5k=50%、10k=83%、15k=83%（15k 多花 9.3% 没多赢） |

**本周最重要的发现**：两次"修机制"反而造成了回归，都源于同一个错误 ——
把某个环节的失败当成整个任务的失败。可靠性机制的风险不在它不生效，
而在它**生效得太广**。

> 完整评测（方法 / 两轮数据 / 配对 / 失败模式 / 11 条局限）：
> [docs/agent-eval.md](docs/agent-eval.md)。
> 错误分类与恢复矩阵：[docs/error-taxonomy.md](docs/error-taxonomy.md)。
> 三道防跑偏：[docs/guardrails.md](docs/guardrails.md)。
> 预算与早停：[docs/budget.md](docs/budget.md)。
> 演示脚本：[docs/gif-script-w11.md](docs/gif-script-w11.md)。
> 数字可核对：`python -X utf8 scripts/verify_resume_numbers.py`。

> 取舍证据（三处更好 + 两处碍事，每条带实测）：
> [docs/langgraph-vs-handwritten.md](docs/langgraph-vs-handwritten.md)。
> 架构与字段表：[docs/agent-architecture.md](docs/agent-architecture.md)。
> 人机中断演示（interrupt → 批准 → 继续）：录制脚本
> [docs/gif-script-w10.md](docs/gif-script-w10.md)。
> 轨迹可回放：`qa_runs_w9*/`、`qa_runs_w10*/trajectories/*.json`（各 10 任务 × 3 轮）。

**跨层规则是硬的**：

| 规则 | 为什么 |
| --- | --- |
| `app/rag/` 与 `services/` **不 import fastapi** | 依赖注入是路由层的事；服务层只接受构造参数 |
| `app/rag/` **不 import streamlit** | UI 只有展示职责。所以 567 条测试**不需要 Streamlit** 就能跑 |
| UI **不 import** rag 内部实现 | 只用四个装配点，改检索逻辑不影响界面 |
| 相似度**只有一个入口**（`vector.cosine`） | 没有"直接算内积"的旁路，防住"忘了归一化"这个静默 bug |
| **检索参数只有一个出处**（`settings.RagConfig`） | top_k / 阈值 / chunk / overlap / strategy 各写一份时，"默认值是多少"会有四个答案（本周真踩过） |

这三条不是洁癖 —— 它们各自对应一个**会静默出错**的场景。详见
[rag-architecture.md](docs/rag-architecture.md) 与 [streamlit-ui.md](docs/streamlit-ui.md)。

### 目录

```
app/
├── ui/              ★ Web UI（主交付）
│   ├── streamlit_app.py  上传 / 索引进度 / 流式 / 引用展开 / 四类健壮性
│   └── evidence.py       LCS 找依据句 → 原文高亮
├── rag/             RAG 三段骨架（W4）
│   ├── schema.py    ★ Document / Chunk（page 从第一步就在结构里）
│   ├── query.py     QAEngine + QATiming（分阶段打点）
│   ├── deploy_config.py  免费层降级决策（hashing vs bge）
│   ├── loaders/     ① 解析
│   │   ├── clean.py     四类噪声四种判据 + "清洗不改写正文"的红线
│   │   ├── pdf.py       pypdf 逐页 + pdfplumber 表格 → Markdown；跨页拼接记 span
│   │   ├── docx.py      段落 + 标题层级进 metadata；表格同 PDF 格式
│   │   └── markdown.py  按 # 分节；围栏内的 # 与 | 都不算结构
│   ├── splitters/   ② 切分
│   │   ├── base.py        ChunkSize（含 overlap<chunk 约束）+ Splitter Protocol
│   │   ├── delimiter.py   DelimiterSplitter：中文分隔符优先级 + 只合并完整原子片
│   │   └── recursive.py   兼容层（周三的 import 路径 → DelimiterSplitter）

│   ├── embedding/   ③ 向量化
│   │   ├── vector.py    归一化 + 余弦（全链路唯一的相似度入口）
│   │   ├── bge.py       bge-small-zh-v1.5（512 维 / 512 token；query 侧自动加前缀）
│   │   └── hashing.py   字符 n-gram 哈希（无语义；CI 与降级用）
│   ├── stores/      ④ 入库
│   │   ├── base.py      VectorStore Protocol（score 钉死为余弦相似度，越大越像）
│   │   ├── chroma.py    ChromaStore：PersistentClient + cosine + where/页码过滤
│   │   └── memory.py    InMemoryVectorStore（不持久化，测试用）
│   ├── generation/  base.py（⑥ 生成：带 [n] 引用的答案）
│   ├── indexing.py  Indexer + IndexReport（串 ①②③④）
│   ├── retrieval.py Retriever（⑤ query→TopK，只调 embed_query）
│   ├── pipeline.py  RagPipeline（唯一装配点：强制共用 embedder 与 store）
│   ├── summarize.py map-reduce + 流式（W4 前的代码，本次只把 Chunk 改名 SummarySegment）
│   └── replay.py    DEMO_REPLAY：录屏/联调用的同构回放
├── services/        extractor.py（规则+extract_rule_based）· llm_extractor.py（LLM+校验回灌）
├── schemas/         extract.py（含可选 degraded）· chat.py
└── cli/             summarize.py · ask.py（RAG 问答：python -m app.cli.ask）
app/ui/              streamlit_app.py（Web UI：上传 / 索引 / 流式 / 引用展开）
                     └ 启动：streamlit run app/ui/streamlit_app.py  → :8501
scripts/             smoke_llm · demo_tools · consume_sse · cost · cost_model
                     latency_breakdown · record_demo · measure_tokens · drill_*
                     rag_cost_compare（长上下文 vs RAG：成本/注意力/更新代价）
                     bge_prefix_ab（query 指令前缀 A/B，走真实链路）
                     chroma_acceptance（100 条入库 + 10 条已知答案）
                     rag_e2e_demo（完整链路：引用 / 越界编号 / 拒答）
                     embedding_score_probe（阈值可分性）· measure_memory（内存实测）
                     rag_bench（五个耗时数字 + 检索占首 token 多少）
                     regression_w4（跨层回归：API/prompts/summarize/CLI/AB）
static/index.html    前端单页（fetch + ReadableStream，含中断/重试）
tests/               1047 个**全离线**测试
  ├── fake_llm.py    FakeLLMClient（可复用，支持固定回复/脚本/异常/流式）
  ├── conftest.py    autouse: 默认注入离线规则版（拔网线也全绿）
  ├── test_rag_skeleton.py  RAG 骨架 48 条：结构不变量 + 三段链路
  ├── test_loaders.py     统一解析 70 条：页码 / 表格 / 扫描件 / 清洗不变量
  ├── test_embedding.py   向量层 24 条：手写余弦 vs numpy / 归一化契约 / query 前缀
  ├── test_chroma_store.py 持久化 39 条：distances 方向 / 重启后数据在 / where 过滤
  ├── test_rag_query_chain.py 问答链路 38 条：中文边界 / metadata 继承 / 引用解析 / 拒答
  ├── test_rag_query_timing.py 编排与打点 21 条：事件顺序 / 分阶段耗时 / 拒答不调模型
  └── fixtures/      make_fixtures.py 脚本生成样本（review 可读）
app/prompts/         模板库：{qa,summarize,classify,extract}/vN.jinja2 + schema.py
  ├── loader.py      load_prompt(name, version) · 版本切换 · 硬编码业务词检查
  └── hardcoded_blocklist.txt  业务词黑名单（模板含它就拒绝渲染）
eval/prompt-sets/    prompt A/B 输入池（4 类 × 10 条，每条带判定标准）
docs/                api-spec.md（冻结契约 v1.1）· cost.md · sse.md · SETUP.md
                     prompt-patterns.md（四范式实测）· system-prompt.md（四要素 + A/B）
                     prompt-templates.md（模板库）· structured-output.md（structured_call）
                     ab-scaffold.md（输入池 + 脚手架）· prompt-ab.md（四类 A/B 报告）
                     rag-architecture.md（三段全景 + 每段输入输出）·
                     document-parsing.md（统一解析：页码为何错位 / 表格 / 扫描件 / 清洗红线）·
                     embedding.md（归一化为何必须 / bge 实测 / query 前缀 A/B / API vs 本地）·
                     chroma-store.md（distances 方向 / 持久化 / metadata 规范 / 100 条验收）·
                     rag-query-chain.md（overlap 必答 / 中文边界 vs LangChain / 引用三层 / 拒答阈值）·
                     streamlit-ui.md（检索占首 token 多少 / 流式事件顺序 / 引用展开 / 四类健壮性）·
                     deploy-notes.md（免费层内存实测 / hashing 降级 / 5 个部署坑）·
                     design-decisions.md（6 条决策 + 代价 + 长上下文必答）
                     why-i-use-langchain.md · container-networking.md
```

---

## 快速开始（三条命令）

```powershell
uv sync                                                      # ① 装依赖（Python 3.11）
Copy-Item .env.example .env                                  # ② 填 LLM_API_KEY / BASE_URL / MODEL
uv run streamlit run app/ui/streamlit_app.py                 # ③ 打开 http://localhost:8501
```

打开后：上传 `tests/fixtures/sample50.pdf` → 点「索引」→ 问「违约金怎么算」
→ 展开「参考来源」看原文高亮。**没有 LLM key？** `streamlit_app` 的检索/索引
链路仍可演示；完整问答需要 `②` 的端点。

> **编辑 `.env` 的一条警告**（来自真实 clone 验证的卡点）：`Copy-Item` 复制
> 没问题；但**用 PowerShell 重定向/`Set-Content` 手写 `.env` 会落成 ANSI/GBK
> 编码**，dotenv 按 UTF-8 读取时直接 `UnicodeDecodeError`（报错位置在中文注释
> 行，看起来像库的 bug）。用编辑器（VS Code 右下角确认 UTF-8）编辑，
> 或写入后执行 `[System.IO.File]::ReadAllText("$PWD\.env")` 能无异常读通即可。

<details>
<summary>API 侧（可选）</summary>

```powershell
uv run uvicorn app.main:app --reload      # http://127.0.0.1:8000/docs
curl.exe http://127.0.0.1:8000/health     # {"status":"ok"}
```

</details>

> **首次用 `bge-small-zh` 会下载 92 MB 模型**（加载约 16 秒）。国内直连
> `huggingface.co` 会 DNS 失败，代码默认走 `hf-mirror.com`；也可自己设
> `HF_ENDPOINT` / `HF_HOME`（`HF_HOME` 建议指到本项目 `.cache/hf`，别落 C 盘）。
>
> **不想下载？** 默认就是 `hashing`（1 MB，纯 CPU，只有字面检索）。
> 语义检索才需要 bge。

`.env` 里 5 个必需变量：

| 变量 | 说明 |
| --- | --- |
| `LLM_API_KEY` | 必填；空字符串会被启动校验拦下（比留空跑到 401 好） |
| `LLM_BASE_URL` | OpenAI 兼容端点，含 `/v1`；换供应商只改这一行 |
| `LLM_MODEL` | 模型名（**必须支持 `role=tool` 消息**，见下文「踩过的坑」） |
| `LLM_TIMEOUT` | 单次 HTTP 往返超时（秒） |
| `LLM_MAX_RETRIES` | SDK 内部重试，`0–5`；整体最坏耗时 ≈ `timeout × (1+max_retries)` |

验证：

```powershell
curl.exe http://127.0.0.1:8000/health
# {"status":"ok"}

curl.exe -s -X POST http://127.0.0.1:8000/api/v1/extract `
  -H "Content-Type: application/json" `
  --data-binary "@body.json"
```

> Windows 上必须用 `curl.exe`（PowerShell 的 `curl` 是 `Invoke-WebRequest` 别名），
> 且 JSON 用 `--data-binary "@file"` 传，行内引号会被 PowerShell 吃掉。

---

## 调优数据摘要（W5）

> 完整方法与局限见 [retrieval-tuning-final.md](docs/retrieval-tuning-final.md)。

**配置**：`recursive / chunk=500 / overlap=50 / top_k=5 / 阈值 0.575`

| 指标 | 值 | 说明 |
| --- | ---: | --- |
| Recall@5 | **40.0%**（16/40） | 当时语料 **1288 段 / 1365 块** + 50 条评测集 |

> ⚠️ **上面这个 1365 块是历史快照，不是当前值。** 当前是
> **26 篇 / 498 段 / 892 块**（检索口径）/ **1251 块**（延迟口径）
> （`chunk_chars=500, overlap=50`），
> 用 `python -X utf8 scripts/corpus_stats.py` 现算。
>
> 2026-11-04 核实发现同一件事在文档里有四个数字（1365 / 1364 / 1160 / 1592），
> 全都"看起来合理"，因为它们分别对应四个不同时间点。**问题不在某个数错了，
> 而在没有一个地方能回答"现在是多少"** —— 现在那个地方是
> `scripts/corpus_stats.py`，`tests/test_corpus_stats.py` 守着文档与实测一致
> （2026-11-05 补上：此前这句话只是自述，那个测试文件并不存在）。
>
> **Recall@5 = 40.0% 这个成绩本身不作废**（它是在 1365 块的语料上测的，
> 那是一份真实的历史结果）；但**不能声称"在当前语料上 Recall@5 仍是 40%"** ——
> 语料和切分规则都变过了（2026-11-04 的短块合并就改变了 Markdown 的块数）。
> 要引用当前成绩必须复跑。

| Recall@10 | 42.5% | 5→8 有提升，8→10 零提升 → 问题在召回不在排序 |
| MRR | 0.2402 | |
| 事实型 Recall@5 | 43.3% | |
| 多跳 Recall@5 | **30.0%** | 只有 10 条，1 条 = 10pp |
| 拒答准确率 | 4/10 | 分数不含"能不能回答"，这是上限 |

> ⚠️ **看到别处的 32.5% / 37.5% 不要以为矛盾** ——
> 它们是**参数与语料演进的不同阶段**，不是三个互相打脸的数。
> 谱系对照表（哪个数字对应哪版语料、哪个块数、哪个阈值）见
> [retrieval-tuning-final.md §〇·二](docs/retrieval-tuning-final.md)。
>
> 一句话：**Recall@5 与拒答阈值无关**，所以「32.5% 是因为阈值 0.40」是错的读法。

**三条有数字支撑的取舍**：

1. **不用语义切分**：Recall 37.5% vs 40.0%（**不显著，p=1.0**），
   索引慢 **4.7 倍**。根因是**语料 70% 的段短于 `semantic_min_chars`**，
   它无从发挥 —— 不是实现不行。
2. **不用相邻块扩展**：克制版 +2.5pp 但 token **+44%**、**p=1.0**；
   激进版 +7.5pp 但本质是把 k 从 5 加到 14。
3. **过滤是唯一只涨不跌的改动**：单文档 65%→**90%**、
   仅表格 80%→**100%**、按章节 55%→**95%**，**丢失命中全 0**。

> ⚠️ **这些数字只能做相对比较**：50 条里 1 条 = 2pp，
> 且金标是单人标注、语料是自造的技术文档。
> **不能拿它说"我们的检索准确率是 40%"**。

---

## W6 四配置消融（v0.5.0 主交付）

> **这一节是 W6 的全部结论。** 那一周加了四层能力，最终结论是**三层都不该上**。
> 完整数据见 [ablation-four.md](docs/ablation-four.md)。

### 严格累加的四组（k=5，候选 20，**当时 1364 块**）

| 组 | Recall@5 | Δ | MRR | 拒答 | p50 延迟 | 上下文 token | 省 token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ① 朴素向量 | **40.0%** | — | 0.2457 | 4/10 | **138 ms** | 624 | — |
| ② +混合检索(RRF) | 35.0% | **−5.0pp** | 0.2641 | 7/10 | 144 ms | 640 | — |
| ③ +精排 | **50.0%** | **+15.0pp** | 0.4410 | 4/10 | **17676 ms** | 850 | — |
| ④ +压缩 | 50.0% | +0.0pp | 0.4410 | 4/10 | 17676 ms | **496** | **41.6%** |

### 三条"不进链路"的理由

| 层 | 数字 | 判定 |
| --- | --- | --- |
| **混合检索** | R@5 **−5.0pp**（救回 0、丢 2）。但候选广度更大：R@20 是 62.5% vs 50% | 不用。RRF 偏好共识，而本项目候选集 **86% 独有** —— 结构性冲突 |
| **精排** | **+22.5pp**（35.0%→57.5%，40 条口径）但单 query **12.1 秒**，占链路 **99.2%** | 不用（暂）。这是"验证过但用不上"的一层，等异步/GPU |
| **压缩** | 省 41.6% token，但**上下文预算只用掉 17.7%** | 不用。省下的 token 换不来任何东西 |

> **三个精排数字别混读**（2026-11-04 统一口径后整理）：
>
> | 数字 | 样本 | 测的是什么 |
> | --- | ---: | --- |
> | **+15pp** | 40 条 | 累加链上的**相邻差**（混合→精排），配 p=0.0703 |
> | **+25pp** | 20 条（前 20） | 只看前 20 条时的**有/无差**（35%→60%） |
> | **+22.5pp** | 40 条 | **有/无精排的直接差**（35.0%→57.5%）← 对外引用用这个 |
>
> `+25pp` 与 `+15pp` **不能直接比较** —— 那是在比两个不同样本量的估计。
> 详见 [latency.md](docs/latency.md) 开头的口径说明。

### W6 最值得记的一条：一个错了 50% 的归因标签

W5 把 15 条错例（50%）判成「② 术语/同义词未命中」。W6 两条独立证据推翻它：

1. 逐条查：那 15 条里 **0 条含稀有标识符**（12 条只共享高频普通词、3 条零交集）
2. 端到端：接上混合检索后**救回 0 条**（W5 §5.2 预写的判据是"只救回 1~2 条 → 假设错了"）

**真因**：旧 `classify()` 把"不是多跳/不是表格/不是断句"的题**兜底成 ②** ——
那是默认分支，不是判断。重写后：⑤长块 8 / ③多跳 7 / ⑦语义区分度 6 / ⑥零交集 1 / **② 0 条**。

> 一个占 50% 的错误标签，会把整周的改进方向带偏两天。
> 详见 [error-attribution.md](docs/error-attribution.md)。

### 延迟打点的四段占比

| 段 | 均值 | 占比 |
| --- | ---: | ---: |
| query 编码（bge） | 173.8 ms | 1.0% |
| 向量检索 | 122.0 ms | 0.7% |
| BM25 | 6.5 ms | 0.0% |
| **精排** | **16679.5 ms** | **98.2%** |

> 内存实现下 `search_ms` 122 ms 是纯 Python 遍历 **1364 个向量**（无 ANN 索引，
> 这是 latency 实验当时的语料规模；当前是 814 块，见 `scripts/corpus_stats.py`）。
> 生产用 Chroma+HNSW 会快得多。详见 [latency.md](docs/latency.md)。

## 容量与压测（W12，v1.4.0）

> 完整方法、两轮数据、拐点判定与局限见
> [docs/performance.md](docs/performance.md)。**下方数字是 hashing
> 语料 + 单机注入口径**，换 bge/公网后需复测。

**能扛多少**：检索-only 热缓存下 **27 QPS 无损**（P50=3-4ms 全档恒定，
P95≤8ms，错误率 0%，两轮复现差 <4%）；50 并发需求 67 QPS 时单 key
配额挡掉 55%（429，P50 仍不变）。完整链路 P50=2.4-2.7s，由上游 LLM
决定（本系统贡献 <1%），缓存命中时 0 模型调用。

**先坏在哪**：限流配额，不是延迟、不是 5xx、不是队列。50 并发的
"错误"构成 = 429 占 55.7%（保护机制在正确工作）+ 5xx = **0**。
队列过载表现为 429 背压（深度触顶 + 动态 Retry-After），排空后自动恢复
（fault_drill.py 三条演练实证）。

**怎么扩**：① 调大 `PLATFORM_KEY_QPS`/`PLATFORM_GLOBAL_QPS`（配额挡的
先调配额）；② 多实例前**必须 Redis 化限流**（内存桶单实例边界，
api-spec v2.0 写明）；③ 检索缓存命中率随多实例稀释但不出错
（key 含配置指纹）；④ 完整链路的 QPS 上限在 LLM 网关侧，
服务侧只有缓存与更快模型两条路。

## 系统可观测性（W13，v1.5.0）

> 完整设计：[docs/observability.md](docs/observability.md)（指标清单 +
> 告警阈值依据）与 [docs/alert-thresholds.md](docs/alert-thresholds.md)
> （阈值唯一合法来源：W12 拐点数据）。

**三级 trace**：`trace（一次请求）→ span（一段操作）→ generation（一次
LLM 调用）`。trace_id = request_id（W8 日志链不另起编号）。为什么三级：
span 描述"系统做了什么"，generation 描述"模型做了什么"——合成一级就
回答不了"这次请求贵在检索还是贵在生成"。12 个 span 覆盖 HTTP 根 /
检索（embed/vector/cache_hit/bm25/fusion/rerank/compress）/ LLM
（structured/stream/qa_answer/extract）/ Agent（model_step/tool）。

**对账**：六个 LLM 入口每次调用的 `response.usage` 原样落
`usage_ledger`（只 INSERT），与 trace 聚合侧逐 token 比对，误差 >5%
自动报三类漏记 signature（漏重试 / 漏 judge / 流式 usage 未开）。
20 条验证实测抓出并修复：extract 漏埋点（成本低估 45%）+ 两套单价公式。

**告警阈值不抄行业默认值**：本系统检索 P95 基线 10ms——套用"P95>3s"
永不触发 = 自称有监控。4 条规则每条 rationale 指向 W12 实测出处；
静默期（同小时同规则一次）+ 恢复通知；演练 5 条全过。

**看板**：`streamlit run app/ui/observability_board.py`——四块（概览 /
延迟分布 / 成本 / 错误告警）+ 聚合→trace→span 下钻。三问 30 秒可答：
哪里慢（延迟序列）、哪里贵（成本排行+重试单列）、在失败什么（告警状态）。

## MCP 能力（W13，v1.5.0）

> 完整记录：[docs/mcp-server.md](docs/mcp-server.md)（7 帧原始 JSON-RPC
> 留档 + Host/Client/Server 分工 + MCP vs Function Calling 对比表）。

**定位**：MCP 与 Function Calling 是上下层不是竞争——MCP 标准化
**能力的发现与调用**（tools/list → tools/call 的帧格式），模型怎么决定
调用是 Function Calling 的事。同一个"读文件"能力：FC 只在你的 Agent
代码里能用；MCP 写一个 Server，任何支持 MCP 的 Host 都能发现并调用。

**两个 Server**：
- `scripts/mcp_min_server.py`——协议探针（hello/ping/add），7 帧原始
  交互留档（initialize 协商 → notification → list → call）；
- `scripts/mcp_fs_server.py`——文件系统 Server：4 工具（list_dir /
  read_file / search_files / **write_file 默认禁用**）+ fs:// 只读资源
  （分页）+ summarize_file 提示模板。

**安全（本周最重要的 20 行代码）**：路径校验必须 `resolve()` 之后再做——
`..` 与符号链接在字符串层面看不出来，`startswith(白名单)` 会通过代码
评审却挡不住 `白名单/../etc`。五道闸全在一个入口，5 条攻击测试
（../ 逃逸 / 绝对路径 / 符号链接 / 超大文件 / 越权写）全部被拒且
error_type 可读（W11 错误契约同构）。

**端到端**：`scripts/mcp_fs_e2e_host.py` 自写 host 完成"读 md 并总结
要点"，7 次调用无多余——决策在 Host，执行与安全兜底在 Server。

## v1 已知问题

> **这一节是这份 README 里最该被读的部分。**
> 召回率不高不是问题（任何人第一次都这样）；**不知道它哪里不好**才是问题。
> 每条都写清"现状 / 为什么 / 怎么修"。

### 🔴 阻断类（会让线上不能用）

> **优先级声明**：第 1 条是**唯一"改一行配置就能解决、却卡了整周"的问题**。
> 它的优先级**高于任何新实验** —— 因为这周做的四层检索（BM25/融合/精排/压缩）
> 全部只产出**检索层**数字（Recall / MRR），
> 而"问答能不能用"的七个指标里有**五个没有数据**：
> 端到端答案正确率、忠实度、幻觉率、拒答对错、引用是否支撑结论。
>
> **简历上能写的**：Recall@5 40%、四配置消融、精排 +25pp 但超时 8 倍 —— 都是真的。
> **不能写的**：问答准确率 X% —— 那个数**不存在**。

| # | 问题 | 现状 | 为什么 | 怎么修 |
| --- | --- | --- | --- | --- |
| ~~1~~ | ~~**真模型问答路径一次都没跑过**~~ | ✅ **W6 周日已解决**：跑通 20 条，答案正确率 **75%**、幻觉引用 0 个 | 根因不是凭据，是**本地回环走了系统代理**（httpx 默认 `trust_env=True`）+ **模型名写错**（`buddy/glm-5.3` 少了 `-pool`）。两个坑都返回误导性的 `502 未配置凭据` | 已修：`_build_client` 传 `trust_env=False`；模型名改 `buddy-pool/glm-5.3`。见 [answer-quality.md](docs/answer-quality.md) |
| 2 | **线上链接未创建** | ✅ **2026-11-04 已创建并跑通** | 需要 GitHub 账号授权 + 公网 LLM 端点，之前两者都没有 | 已部署：`app/ui/streamlit_app.py` + DeepSeek 官方 API。见 [deploy-notes.md §线上验证结果](docs/deploy-notes.md) |
| **2.1** | **线上还需要一个公网 LLM 端点** | ✅ **已解决**：用 DeepSeek 官方 API（`deepseek-chat`） | 本地 `127.0.0.1:8326` 部署后指 Cloud 容器自己 | 见 [deploy-notes.md §线上可用的三条路](docs/deploy-notes.md) |
| 3 | **免费层语义检索降级** | 线上默认 `hashing`（只有字面相似）。**注意：那跑的不是评测的那套** | bge 实测占 **528 MB**，加框架开销撞 1 GB 上限 | ONNX 量化版（未验证）/ 付费层 / 换 API embedding。**折中**：部署侧装 BM25（纯 Python，~20 MB），它恰好补上"无 torch 时"的字面检索能力 |
| ~~2.2~~ | ~~**部署依赖文件 Cloud 根本不会读**~~ | ✅ **W7 周一已修**：文件原来叫 `requirements-deploy.txt`（Cloud 不认这个名字），且计划"在 Advanced settings 里指定"（**没有这个选项**）。实际会命中根目录的 `uv.lock` → 装 900 MB 的 torch | 根目录有 `uv.lock`，它的优先级**高于** `requirements.txt`，所以"放根目录"这条路是堵死的 | 已挪到 **`app/ui/requirements.txt`**（入口目录先被搜）。`test_deploy_manifest_is_where_cloud_actually_looks` 守着 |
| ~~2.3~~ | ~~**线上 import fastapi 崩溃**~~ | ✅ **W7 周一已修**：`client.py` 顶层 `from fastapi import Depends`，而部署依赖不含 fastapi → `ModuleNotFoundError` | **本地 `.venv` 装了 fastapi，所以 pytest 全绿、`streamlit run` 正常** —— 本地全绿证明不了线上能跑 | fastapi 隔离到 `app/core/llm/deps.py`。`test_deploy_runtime_boundary.py` 在子进程里屏蔽 fastapi 后导入整条 UI 链，**本地就能抓到** |
| **2.4** | **短块/目录污染检索**（部署成功后才暴露） | ✅ **已修**：105 块里 17 个短块、目录块霸占 Top-1 | `hashing` 按字符重叠排序 → **越没内容的块排得越前**。实测「训练损失怎么变化」第 1、2 名是 9/11 字符的标签行 | 短块合并（<40 字符）+ 目录排除（锚点占比≥0.5）+ 图片行丢弃。见 [deploy-notes.md §检索质量](docs/deploy-notes.md) |

> **P0-1 解决后，剩下的"能不能说它能问答"的缺口**（不再阻断，但还没"好"）：
> - 端到端正确率 75%（n=20，单次，单人判定）—— 有数字了，但样本小
> - 忠实度 / 幻觉率**未逐句量化**（只验了"没编造引用编号"，没验"每句断言都有依据"）
> - 拒答只在 20 条里的 4 条测了（4/4），**全 50 条的拒答对错仍未测**

### 🟡 能力类（能用但达不到"好"）

| # | 问题 | 现状 | 为什么 | 怎么修 |
| --- | --- | --- | --- | --- |
| ~~4~~ | ~~**召回率没有基线**~~ | ✅ **W5 已解决**：50 条评测集（30 事实 + 10 多跳 + 10 拒答），Recall@5 **40.0%** / Recall@10 42.5% / MRR 0.2402 | —— | 见 [retrieval-tuning-final.md](docs/retrieval-tuning-final.md) |
| ~~5~~ | ~~**TopK 与 overlap 凭直觉**~~ | ✅ **W5 已解决**：`top_k=5`（边际收益拐点，3→5 每 100 token 换 1.93pp）、`overlap=50`（0/50/100 分不出差异，100 是确定的零收益） | —— | 同上 |
| ~~6~~ | ~~**纯向量检索对关键词强查询失败**~~ | ❌ **W6 证伪了这个假设**：那 15 条「术语未命中」里 **0 条含稀有标识符**；接上混合检索后**救回 0 条、丢 2 条**。它们真身是 ⑤长块(8) / ⑦语义区分度(6) / ⑥零交集(1) | 旧归因把"不是多跳/不是表格/不是断句"的题**兜底成 ②**，那是默认分支不是判断 | 已重写归因，见 [error-attribution.md](docs/error-attribution.md) |
| ~~15~~ | ~~**拒答阈值不可靠**~~ | ⚠️ **W5 已知，W6 确认无解**：50 条集上拒答题分数 [0.5549, 0.7958] **完全覆盖**可答题 [0.5157, 0.7207]。精标只把拒答从 0/10 提到 4/10 | 分数不含"能不能回答"这个信息，**不是阈值选错**。调阈值这条路已到顶 | 补语料 / 靠生成层说"材料没提到" / 加重排（成本高） |
| **17** | **精排验证过但用不上** | **W6 实测**：精排 +25pp Recall@5（35%→60%），但单 query **16.7 秒**，占链路 **98.2%** | CPU 上 Cross-Encoder 是量级问题，不是调优问题 | 异步 / 更小模型 / GPU（三者任一可行时再启用） |
| **18** | **混合检索在 top5 上是负收益** | **W6 实测**：−5.0pp（救回 0、丢 2）。但它的**候选广度**更大：Recall@20 是 62.5% vs 纯向量 50% | RRF 偏好共识，而本项目候选集 86% 独有 —— 结构性冲突 | 等精排能进链路时再启用（宽候选 + 精排的组合才用得上那 12.5pp） |
| **19** | **精排/压缩写完了但默认关闭** | 三层（BM25/RRF、精排、压缩）全部 `default=off` | **四配置消融的结论**：没有一层该进链路 | 每层都写了重新启用条件，见 [ablation-four.md](docs/ablation-four.md) |
| 7 | **引用只是"存在"不是"正确"** | 校验了编号是否在给定集合内，**没校验引用的内容是否真支撑那句结论** | 后者需要模型判断或人工标注 | 用 evidence 的 LCS 命中率做弱校验（已有雏形），下一步做严格校验 |
| 8 | **多轮不解决指代** | 保留 3 轮历史，但"它/那个条款"无法关联到文档 | 需要 query 改写 + 实体链接 | W8 |
| 9 | **表格超 512 token 被截断** | **W5 量化，W6 加测**：`chunk=500` 时正文 0/162 越界，**表格 1/117 越界**（1307 字/606 token）。W6 周日再测：**3/1404 块超 512 token**。归因里 8 条表格块因"太长被挤掉" | 表不切分（切碎更糟）是刻意取舍 | 表格单独摘要后再索引；或长块降权 / 表格单独路由 |

> **W5 新增的两条负面结论**（有数字支撑，不是"没做"）：
> - **语义切分不采用**：Recall 37.5% vs 40.0%（**不显著，p=1.0**），索引慢 4.7 倍，
>   根因是**语料 70% 的段短于 `semantic_min_chars`**，它无从发挥。
> - **相邻块扩展不采用**：克制版 +2.5pp 但 token +44%、**p=1.0**；
>   激进版 +7.5pp 但本质是把 k 从 5 加到 14。

### 🟢 工程类（不影响 demo，影响交付质量）

| # | 问题 | 现状 | 为什么 | 怎么修 |
| --- | --- | --- | --- | --- |
| 10 | **多进程写 Chroma 会锁** | 单 worker 正常，多 worker 未测 | SQLite 后端写并发差 | 换 Milvus，或加写队列 |
| 11 | **并发会话内存未测** | `cache_resource` 是进程级单例 | 需要线上观测 | 压测 / 限流 |
| 12 | **docker compose 没接 UI** | 只有 API service | 时间分配给了 README | 加 `ui` service（端口 8501:8501） |
| 13 | **无增量更新** | 只有整份重建 | `delete_by_source` 有了，但没做"改一页只重算那一页" | 按 `store_id` 比对差异 |
| 14 | **无权限隔离** | 所有用户共享一个库 | demo 阶段不需要 | 按 `metadata` 过滤（结构已支持：扁平标量） |
| 16 | **`semantic_min_chars` 不随预算缩放** | 固定 200 字，在 `chunk=300` 时吃掉 2/3 预算 | W5 修 `chunk_chars` 时发现的遗留设计 | 让它随 `cfg.chunk_chars` 按比例缩放 |
| **20** | **语料没有工业文档** | `景深`/`光通量`/`背光`/`同轴` 在语料里**实质出现 0 次**（唯一 2 次来自本 README 的自指声明）。项目名叫 industrial 但语料是技术文档 | 自造语料都是本项目的说明文档 | 要么补 2~3 份真实工业文档（W5/W6 全部数字要重跑），要么按本文开头的「关于 industrial 这个名字」改叙事。**见下方** |

> ### 关于第 20 条：这是唯一会变成诚信问题的缺陷
>
> 项目叫 `industrial-ai-platform`，面试时必被问"语料哪来的"。
> **当前答案必须诚实**：技术文档，不是工业文档。
>
> 修法优先级（我的判断）：
> 1. **改叙事**（成本 ≈ 0，今天可做）—— 已完成，见文首
> 2. 补 2~3 份公开设备手册（成本 = 重跑全部评测 + 重标 50 条）
>
> **选 1 不是逃避**：在语料不匹配的前提下，报"工业知识库准确率"
> 比不报那个数字更糟 —— 那是用一个自己知道不成立的前提去支撑结论。

### 如果我只有一天来继续改，我会按这个顺序

1. **解决凭据 → 跑真模型**（问题 1）。没有真模型，后面所有质量结论都是空的。
   **W5 的答案质量抽检就是因为这个没做成** —— 网关 502，所以文档里没有
   "端到端答案正确率"这个数字。
2. **混合检索**（问题 6）。它是 W5 归因表里最大的一类（15/30），
   且是最便宜的质量提升。**预期写在 W6 动手之前**：能救 ② 类的一部分，
   救不了表格长块那 6 条和 ③ 多跳那 7 条。
3. **把评测集扩到 120 条**（问题 4 的延伸）。50 条里 1 条 = 2pp；
   扩到 120 条后 1 条 = 0.83pp，W6 那些"差 1~2 条"的结论才判得动。

   > **为什么是 120 而不是原计划的 200**：`docs/w7-plan.md` 做过算术 ——
   > 13 份自造文档出 200 条需平均 **7.7 条/份**（比现在的 3.8 翻倍），
   > 得到区间上沿，**必须压榨 8 段、7 段那种短文档**。
   > 而"凑出来的题"的危害是**污染归因** ——
   > 你会以为某个改动无效，实际是那道题本身标得不对。
   >
   > 结论：**宁可要 120 条每条都认真标**。
   > 语料从 13 篇扩到 26 篇后，这两周"扩语料"这件事已经做过一轮，
   > 但题集没跟着扩 —— 见 `docs/w7-plan.md` 的修订。

---

## LLM 接入：三个可验证的结论

这一块不是"能调通"，而是每条都有实测数据支撑。完整记录在
[`learn/llm/`](../learn/llm/)。

### 1. `temperature=0` 不等于「每次都一样」

同一 prompt、`temp=0` 跑 5 次，出了 **3 种**不同输出（差异只落在末句一个词上）。
`seed` 在本机网关上实测**不可复现**：`temp=0 + seed=42` 五次仍出 3 种，
且换 `seed` 有时完全相同、有时不同。

**所以确定性要自己实现**（缓存 / 校验 / 一致性投票），不能指望参数。
对我们的直接影响：**测试里不能断言"模型输出了某个具体字符串"**，
只能断言"字段合法、契约成立"。

### 2. `finish_reason` 才是截断的唯一判据

`max_tokens` 设小时，内容可能停在句号之后、肉眼看像完整句子，但
`finish_reason == "length"` 说明它是被硬砍的。只看长度会误判。

顺带一个坑：推理模型默认开启时，思维链会吃光 `max_tokens`，`content` 返回 `null`。
接入层必须把 `content is None` **当失败**处理，不能 `or ""` 静默成空串 ——
空串会被下游当成"模型说没有"，那是语义错误。

### 3. Function Calling 不是模型执行函数

模型只输出 `tool_calls`（工具名 + 参数 JSON），**执行 100% 在我们这侧**。
`TOOL_REGISTRY[name](**args)` 是我们自己的 Python 在跑。

这个边界决定了一切安全设计：模型会幻觉出不存在的工具名（实测 `send_email`），
会给出类型错的参数，所以 `execute_tool` 的铁律是**任何输入都不抛异常**，
失败也返回结构化数据回灌，让模型下一轮自愈。

工具层还包含：`get_weather`（假数据）、`calculate`（四则运算），
以及并行 `tool_calls` 的按 id 配对回灌、3 轮上限（防无限计费）。

### 成本

基于**真实 usage** 测算（脚本 `scripts/cost_report.py`，单价可配置）：

| 样本 | tokens/次 | 每 1000 次（示例单价） |
| --- | --- | --- |
| 短文本（22 字 / 2 字段） | 198 | 0.56 元 |
| 标准合同（109 字 / 4 字段） | 316 | 1.17 元 |
| 长合同（2,636 字 / 6 字段） | 1,996 | 4.46 元 |

> 单价取"输入 2 元 / 输出 8 元每百万 token"作为示例锚点，**不是任何供应商报价**。
> 关键结论是成本结构：**输出单价通常是输入的 3–5 倍**，
> 所以「少让模型说话」比「少喂正文」更省。
>
> **完整成本模型（含重试期望成本、优化敏感性）见 [docs/cost.md](docs/cost.md)。**
> 一句话结论：回灌重试不是"多一点时间"，是**多 3.5 倍钱**。

---

## 测试能离线跑绿 —— W2 唯一无法伪造的成果

```powershell
pytest -q          # 567 passed，拔掉网线也一样
```

这 行命令为什么值得单独一节：**它能证明实现真的可替换**。
如果测试依赖真实模型，那它测的就不是你的代码，而是供应商的可用性。
W4 加检索、W9 加工具、W12 加缓存，都不会破坏已有契约 —— 因为契约被**离线**测试锁住了。

### 这不是"顺便做到"，是踩出来的

**2026-10-27 的实测事故**：网关凭据过期返回 `502 未配置凭据`，
`LlmExtractor` 于是降级到规则版，响应体多出 `degraded` 键 ——
**契约测试 `test_api.py` 直接挂了**，而那个测试本身一行都没改、也没写错。

那一刻暴露了真问题：**任何依赖外部服务的测试都是定时炸弹**。

### 三层离线策略

| 层 | 手段 | 覆盖什么 |
| --- | --- | --- |
| **单测** | `tests/fake_llm.py` 的 `FakeLLMClient` | 校验回灌、降级、键序、编造拦截 |
| **HTTP 层** | `httpx2.MockTransport` 注入 | SDK 请求构造、`response_format` 是否真的发出 |
| **API 层** | `conftest.py` 的 `autouse` fixture | 默认注入规则版，`test_api.py` 一行不改仍全绿 |

### 为什么 HTTP 层不用 respx（实测做不到）

任务要求"集成测试用 respx 拦截 HTTP"。**实测失败**：

```
httpx  : 0.28.1
httpx2 : 2.16.0
httpx is httpx2 -> False      ← openai 3.37 用的是 httpx2（独立分叉）
respx 只 patch httpx          → 请求真实发到了网络
```

改用 SDK 官方支持的 `http_client=` 注入 `httpx2.MockTransport` ——
在**传输层**拦截，比 respx 的库级 monkey patch 更底层也更稳。
这个事实写成了测试（`test_respx_cannot_intercept_this_sdk`），
将来 SDK 若换回 `httpx`，那条测试会红，提醒我们可以简化。

### `FakeLLMClient` 的契约

它不是 mock，是 **stub** —— 不验证"你调了几次哪个参数"，
而是"给定这个输入，按剧本返回这个输出"。这样测试断的是**业务行为**，不是实现细节。

```python
# 固定回复
FakeLLMClient(replies=['{"甲方": "张三"}'])

# 脚本：第一轮坏、第二轮好（测回灌）
FakeLLMClient(replies=['{"甲方": {"nested": 1}}', '{"甲方": "张三"}'])

# 直接抛异常（测降级）
FakeLLMClient(exc=TimeoutError("boom"))

# 流式（测 SSE / streaming）
FakeLLMClient(stream_text="杭州很美")
```

---

## 换实现：三层约束 + 校验回灌 + 降级标记

### 三层约束，从"软"到"硬"

| 层 | 手段 | 拦的是什么 |
| --- | --- | --- |
| ① prompt | 明确要求只输出 JSON 对象 | 让模型**倾向**正确（不可靠） |
| ② JSON Schema | `response_format={"type":"json_schema", strict: true}` | 结构坏（漏键、多键） |
| ③ Pydantic | 本地校验 `{field: value}` | Schema 也漏掉的语义问题 |

**三层都要**：`response_format` 并非所有网关都真正支持（本机网关接受参数但未必强制），
只靠 prompt 时坏 JSON 相当常见。强约束被网关拒绝时，代码会自动关掉它再试一次 ——
**强约束是优化项，不是前提**。

### 校验失败 → 回灌重试（最多 2 轮）

模型给了不合规输出时，把 **Pydantic 的错误原样喂回去**：

```
你上一次的输出不符合要求，问题如下：
- 字段 合同编号：Input should be a valid string（你给的是 {'nested': 1}）

请只重新输出一个合法的 JSON 对象：键必须与我列出的字段完全一致……
```

比"重试同一个 prompt 碰运气"有效得多，因为错误信息直接告诉了它**哪里不对、错在哪个字段、收到了什么值**。

**为什么是 2 轮**：每轮都是一次真实计费调用 + 秒级延迟。实测坏输出大多第一轮就修好，
第三轮之后收益急剧下降，而用户已经等了 6 秒以上 —— 那时"给个规则版结果 + 标降级"更有价值。

### 一个关键的本地修复：标量归一

**"值的类型不合契约" 和 "值的内容不对"是两回事。**

| 情况 | 处理 | 为什么 |
| --- | --- | --- |
| 模型给 `128000`（数字）而不是 `"128000"` | **本地转字符串** | 常见、确定性可修、零成本 |
| 模型给 `{"nested": 1}`（嵌套对象） | 回灌让模型改 | 真的结构理解错误 |
| 模型给了正文里没有的值 | 丢弃为 `null` | 编造，不许放过 |

把能自己修的推给模型去修，是白花钱 —— 一次回灌要 160 额外输入 token（约 1.2 倍成本）。

### 降级：`degraded: true`

两轮仍失败 / 网络故障 → 规则版兜底并标记（`docs/api-spec.md §2.5`）：

```json
{
  "request_id": "…",
  "data": {"合同编号": "HT-2026-001", "甲方": null},
  "confidence": 0.375,
  "elapsed_ms": 102,
  "degraded": true
}
```

**只在 `true` 时出现这个键** —— 正常结果仍是 4 字段，老客户端零影响。
同时 `X-Extract-Model` 带 `+fallback(原因)` 后缀：头里是**原因**，body 里是**布尔事实**。

实测验证（网关凭据过期时）：

```
body  : {..., "degraded": true}
header: x-extract-model: buddy/glm-5.3+fallback(RetryExhaustedError)
```

换用可用模型后：4 字段、无 `degraded`、header 干净 `trae/qwen-3.5`。

---

## 契约冻住了吗？—— 这是最硬的证据

项目里最重要的一条测试在 `tests/test_api.py`：

```python
def test_service_is_swappable_without_touching_the_route(...):
    """换掉抽取实现，路由与响应形状完全不变。"""
```

W2 做完之后：

| 断言 | 状态 |
| --- | --- |
| `tests/test_api.py` 一行未改 | ✅ |
| 全套测试仍全绿（**断网也是**） | ✅ W2 时 567 passed；当前 **1047 passed**（W8） |
| 响应体正常时仍是 4 字段 | ✅ 实测无 `degraded` 键 |
| 降级时可多 1 个可选字段 | ✅ `degraded: true`，v1.1 向后兼容 |
| 规则版仍可用 | ✅ `EXTRACTOR_IMPL=rule` 一键回退 |

---

## 流式文档摘要（本周主交付）

上传 PDF / DOCX / Markdown → 服务端 map-reduce 分段摘要 → SSE 逐字返回。
前端在 `static/index.html`（打开 `/ui`）。

![流式摘要演示](docs/demo/streaming_summary.gif)

> 15 秒演示（600px / 36 帧 / 646 KB）：选择 50 页 PDF → 进度条推进 → 摘要逐字出现
> → **点中断后立即停止**。截图见 [`docs/demo/ui_screenshot.png`](docs/demo/ui_screenshot.png)。

```powershell
uv run uvicorn app.main:app --port 8000
# 浏览器打开 http://127.0.0.1:8000/ui

# 或走 CLI
uv run python -m app.cli.summarize tests/fixtures/sample50.pdf --stream

# 重录演示（不需要 API key，也不花钱）
$env:DEMO_REPLAY="1"; uv run uvicorn app.main:app --port 8020
uv run python -X utf8 scripts/record_demo.py --port 8020
```

### 演示为什么是脚本录的，而不是人工录屏

`scripts/record_demo.py` 用 **Playwright 驱动系统 Chrome 逐帧截图 + Pillow 合成 GIF**，
不是 ScreenToGif 那类 GUI 录屏工具。三个理由：

1. **可复现**：别人想重录一遍，跑同一条命令即可，不用对着屏幕重新框选区域
2. **无需人工**：不需要有人守着点录制/停止
3. **画面稳定**：固定 viewport，没有通知弹窗、鼠标乱入、窗口遮挡

配合 `DEMO_REPLAY=1`（`app/rag/replay.py`），服务端走预置节奏而**前端代码路径完全真实**
（仍是 `fetch` + `ReadableStream` 解帧）。所以演示确定、快、不花 API 费用。

> 录 demo 时踩到一个坑：Playwright 的**同步 API 不能跨线程**。
> 第一版用后台线程持续截图，一帧都没抓到（异常被 try/except 吞了）。
> 改成 asyncio + 异步 API 才解决 —— 截图任务和页面动作在同一个事件循环里。

### 做了什么

| 层 | 内容 |
| --- | --- |
| `rag/loaders/` | pypdf 逐页抽（页码从 1 开始）· python-docx 抽段落**和表格** · Markdown 按标题切块 |
| 统一模型 | `{source, page, text}`，非分页格式 `page=None`（诚实，不假装有页） |
| `rag/summarize.py` | map-reduce：分段摘要 → 汇总；段数 > 10 走层级汇总 |
| `rag/replay.py` | 演示回放：同构事件序列，供录屏与无 key 联调 |
| `api/v1/summarize.py` | multipart 上传 + SSE（进度与正文同流） |
| `static/index.html` | fetch + ReadableStream 手工解帧（**EventSource 不能 POST**） |
| `CORS` | 放开 `*` 但不开 credentials（规范不允许 `*` + credentials 组合） |

### 首 token 慢，是模型慢还是链路慢？—— 打点回答

用 `scripts/latency_breakdown.py` 在每一层打点（5 次取 p50）：

| 层 | TTFT p50 | 相对上一层的开销 |
| --- | ---: | --- |
| ① 上游直连（裸 httpx，绕过一切我方代码） | **1301 ms** | — 这是**模型+网络的真实下限** |
| ② 经 SDK 封装（+重试层+StreamStats） | 1341 ms | **+40 ms** |
| ③ 端到端（FastAPI + HTTP + SSE 编码） | 1463 ms | **+122 ms** |

**结论：单次请求慢在模型，我方链路只占 162 ms（约 12%），可忽略。**
这个数字就是优化的靶子 —— 想压到 1.5s 以内，换更快的模型或更短的 prompt 才有意义，
优化 FastAPI 是白费力气。

**但长文档的"首字慢"是另一回事 —— 那是我方链路的问题：**

50 页 PDF 按 800 token 切 → 5–9 段 → **串行** map 调用。
用户要等 10899 ms 才看到第一个字，而单次调用只有约 2-3 秒。
**慢的不是模型，是我们串行调了 9 次。**

优化方向（按收益排序）：

1. **map 并发**（`summarize_streaming` 已实现，信号量限 4 路）—— 最大收益
2. **降低段数**：调大 `chunk_tokens`（段少 = 调用少 = 首字快，但单段更贵）
3. **把进度写进流**（已做）：前端能看到"正在总结第 3/9 段"，体感完全不同
4. 换更快的模型 —— 收益最低，因为单次本来就不慢

> 这个打点习惯是后续优化延迟的核心武器：**先分层测量，再动手**。
> 不分层的优化全凭猜测，而猜测通常是错的。

### 长文档压测（50 页 PDF）

| 指标 | 值 |
| --- | --- |
| 解析 + 切分 | 50 段 → 5 块（chunk_tokens=800） |
| 进度首帧 | +3592 ms（用户 3.6 秒就看到"正在总结"） |
| TTFT（首个摘要字） | **10899 ms** |
| 总耗时 | 13713 ms |
| 模型调用 | 6 次（5 map + 1 reduce） |

摘要质量：准确抓出"违约金自第 1 期 1‰ 逐期递增至第 50 期 50‰"这条规律，
并指出了"50 项条款结构完全一致"。

---

## 踩过的坑（都是实测，不是传闻）

| 坑 | 现象 | 结论 |
| --- | --- | --- |
| 某些模型不支持 tool 回灌 | 第二轮 502 `UNSUPPORTED_CONTENT` | 能返回 `tool_calls` **≠** 支持 Function Calling；能力是**双向**的 |
| `exc.body` 已被 SDK 剥壳 | `body["error"]["code"]` 恒为 `None` | 直接读 `body["code"]`，并兜底两种形态 |
| 推理模式吃光 `max_tokens` | `content=None`、`usage` 却正常 | 接入层必须把 `None` 当失败 |
| `request.is_disconnected()` 失效 | 生成器里恒为 `False`，客户端断了还在跑 | `StreamingResponse` 占用了 `receive` 通道；改监听 ASGI `http.disconnect` |
| **项目从未配置 logging** | 所有 `logger.info` 被静默丢弃 | root logger 未配置时 WARNING 以下蒸发；表现为"检测没生效"，实际是"日志没输出" |
| 测试数据每页内容相同 | 无法区分"正常去页眉"和"丢了正文" | 正文必须每页不同；否则测试通过与否都不说明问题 |
| `chunk_tokens` 有隐式下限 | 小预算被静默抬到 200 字/段 | "参数不生效"比报错更难查，下限要可推导 |
| Windows 控制台 GBK | 中文输出乱码/崩 | 脚本内 `reconfigure(encoding="utf-8")` + `-X utf8` |
| msys `sh` 读不懂 GBK 路径 | pre-commit hook 找不到 python | 重装 hook 时置 `PYTHONUTF8=1` |

> 最该记住的一条：**接入任何新模型，第一件事是跑一遍两轮闭环**，
> 而不是验"能不能返回 tool_calls"。后者的通过率远高于前者。

---

## Docker

三个阶段构建（builder → slim-base → scratch 拉入瘦身 rootfs）、非 root、
镜像内没有 uv / tests / `.git`。

```powershell
docker compose up -d --build
docker compose logs -f api
```

### 镜像大小：待重测（不要把旧数字当结论）

| 时间点 | 大小 | 状态 |
| --- | --- | --- |
| v0.1.0（纯 FastAPI，无 LLM/文档依赖） | **157 MB** | ✅ 当时实测 |
| v0.2.0（接入 LLM + 文档解析） | **待实测** | ⚠️ **当前无法构建，见下** |

**为什么不能沿用 157 MB**：v0.2.0 的运行时依赖新增了
`openai`(约 10 MB) + `lxml`(约 8.5 MB，python-docx 带) + `pypdf`(约 3.8 MB)
+ `tiktoken`(约 2.4 MB) + `python-docx`(约 2.3 MB) + `regex`(约 1.4 MB)
+ `markdown`(约 0.3 MB)，净增约 **28–30 MB**。
所以真实值大概在 **180 MB 上下** —— 但**这是估算，不是实测**，不能写进表格当结论。

> **这个数字要么实测、要么标明待测。** 实测命令：
> ```powershell
> docker build -t industrial-ai:sizecheck .
> docker image ls industrial-ai:sizecheck --format '{{.Size}}'
> ```
> CI 的 docker job 也会打出这个数（只记录不设阈值 ——
> 镜像大小随基础镜像更新波动，硬设阈值会变成"定期假失败"）。

**当前环境为何构建不了**：Docker Desktop 的代理设为 `127.0.0.1:7897`（manual 模式），
而该代理未运行；容器内无外网，`uv sync` 拉不到 `requests`/`pydantic-core` 等 wheel，
构建在 builder 阶段就失败。**这不是 Dockerfile 的问题** —— 代理起来后即可完成。

容器内的坑：

- **容器里的 `127.0.0.1` ≠ 宿主机**，所以 uvicorn 必须 `--host 0.0.0.0`；
  健康检查故意打容器内 `127.0.0.1` —— 它要判断"容器里的进程活没活"。
- 把 `.env` 的 `PORT=8000` 改成 `PORT=abc`，容器会进入 `Restarting` 循环，
  日志里是 `Invalid value for '--port'`。这个错误发生在**容器里**而不是 compose 解析期，是有意设计的。
- `.env` 同时被 `.gitignore` 和 `.dockerignore` 排除，不会烤进镜像层。

---

## 开发

```powershell
uv run ruff check .         # lint
uv run ruff format .        # format
uv run pytest --cov=app     # 95 tests + coverage
uv run pre-commit install   # 装 git hooks（clone 后跑一次）
```

CI 在 [`.github/workflows/ci.yml`](.github/workflows/ci.yml)：
Python 3.11 → `uv sync` → `ruff check` → `ruff format --check` → `pytest`。
**不需要真实 API key** —— 所有测试都用假 client 离线跑，这正是"服务层不依赖
fastapi、抽取器接受注入 client"的直接收益。

---

## 企业业务侧：合同审批模块（W14，v1.6.0）

补企业信息化能力（JD 第 6/9 条）的完整业务模块：MySQL 8 + SQLAlchemy 2.0
的 5 表建模、5 态审批状态机、乐观锁并发控制、报表聚合与 CSV 导出。
设计文档：[docs/module-contract-approval.md](docs/module-contract-approval.md)。

![合同审批 30 秒演示：建合同 → 两级审批 → 20 并发 409 冲突 → 审计日志](docs/contract-approval-demo.gif)

> 演示由 [scripts/make_contract_gif.py](scripts/make_contract_gif.py) 从 Gate 验收的
> 真实时序逐帧渲染（不录屏）：帧里的 200/409 分布、版本号推进、审计日志行
> 全部来自 2026-11-30 的实测（docs/backend-month.md 台账）。重录：
> `.venv\Scripts\python.exe scripts\make_contract_gif.py`。

### 五张表（每张对应一个可讲的设计决定）

| 表 | 职责 | 设计点 |
| --- | --- | --- |
| `customers` | 客户，外键目标 | name 唯一 |
| `contracts` | 合同主表 | `amount_cents` 用「分」存整数（FLOAT 有 0.1+0.2≠0.3 误差）；`version` 乐观锁 |
| `approval_nodes` | 审批节点 | 金额路由：<10 万一级（manager），≥10 万两级（+director） |
| `approval_logs` | 审计日志 | 只 INSERT 不改不删 —— 塞主表 JSON 等于"改合同等于改历史" |
| `idempotency_keys` | 幂等键 | sha256(key) 主键，同 key 重放首次结果 |

### 并发正确性（本模块区分度最高的部分）

审批在一个事务里改三张表（节点 + 主合同 + 审计日志）；请求体必填
`expected_version` 做乐观锁校验，`with_for_update` 辅助杜绝校验窗口双写。
**实测（tests/test_approve_concurrency.py）**：20 并发同时 approve
→ 恰好 1 个成功、19 个 409 `VERSION_CONFLICT`、`approval_logs` 只多 1 条
（失败事务全部回滚，无半提交）。**必须 MySQL 验证** —— SQLite 默认串行化
写入，"只有一个成功"根本测不出来。

### 快速开始

```powershell
docker compose -f docker-compose.biz.yml up -d mysql   # MySQL 8（端口 3307）
$env:BIZ_DB_URL = "mysql+aiomysql://biz:biz_dev@127.0.0.1:3307/biz_contracts"
uv run alembic upgrade head                             # 建 5 张表
uv run uvicorn app.main:app --reload                    # API 挂在 /api/v2/*
```

### 分层纪律（延续"契约冻结"思路）

```
app/biz/state_machine.py    纯函数：5 态 7 条合法迁移，非法一律 409（不 import DB）
app/biz/approval_rules.py   纯函数：金额阈值 → 节点链（不 import DB）
app/biz/service.py          事务边界全部在这里（行锁读 + 版本校验 + 三表写入）
app/biz/repository.py       读路径 + 报表 SQL（GROUP BY 月 × 客户在数据库聚合）
app/api/v2/contracts.py     HTTP 形状：5 类端点，错误体/鉴权/幂等头沿用 v2 契约
```

纯函数测试（28 条）毫秒级离线跑；DB 测试（并发/幂等/报表）容器不在时
自动 skip，离线套件永远绿。

---

## 文档

- [docs/api-spec.md](docs/api-spec.md) —— **v1 契约**（现 v1.1，新增可选 `degraded`），唯一不能动的文件
- [docs/cost.md](docs/cost.md) —— 成本模型：规则 vs LLM、回灌重试的真实代价、优化敏感性
- [docs/sse.md](docs/sse.md) —— SSE vs WebSocket vs 长轮询、双换行为什么是硬要求、
  裸 SSE 的 flush 时机、TTFT 口径、网关故障记录
- [docs/SETUP.md](docs/SETUP.md) —— 从零搭环境（Windows：uv / git / GitHub 连通性）
- [docs/prompt-patterns.md](docs/prompt-patterns.md) —— zero-shot / few-shot / CoT /
  Self-Consistency 四范式实测：哪个赢、赢多少、为什么推理模型不该再加 CoT 提示
- [docs/system-prompt.md](docs/system-prompt.md) —— System Prompt 四要素拆解 + 宽松 vs 严格
  的 A/B 对抗测试：拒绝率为什么会骗人、判定器返工记录
- [docs/prompt-templates.md](docs/prompt-templates.md) —— 四类模板库（qa/summarize/classify/
  extract）：目录规范、模板自述、版本机制、**硬编码业务词检查**、真实模型端到端验证
- [docs/structured-output.md](docs/structured-output.md) —— `structured_call`：本网关
  `response_format` 为何"接受但不强制"、Pydantic 报错回灌、`max_tokens` 被思维链打爆两次
- [docs/ab-scaffold.md](docs/ab-scaffold.md) —— 40 条输入池（采集纪律 + 数据泄漏检查）与
  A/B 脚手架（固定温度/seed、结论阈值、混淆矩阵、幻觉率）
- [docs/prompt-ab.md](docs/prompt-ab.md) —— 四类模板 A/B 报告：extract v2 因**契约修复**
  胜出 +63pp，qa/summarize 因"分步结构"在推理模型上反而更差
- [docs/why-i-use-langchain.md](docs/why-i-use-langchain.md) —— 为什么本项目的结构化输出链路
  不用 LangChain：它抽象掉的那层恰好是我必须自己控制的那层（含完整失败栈）
- [docs/container-networking.md](docs/container-networking.md) —— 容器化验收：为什么
  `docker compose` 里**必然**返回 `degraded:true`（`127.0.0.1` 的语义 + 网关鉴权两个独立原因）
- [docs/rag-architecture.md](docs/rag-architecture.md) —— **RAG 三段全景图**：索引（解析→切分→
  向量化→入库）/ 检索（query→相似度→TopK）/ 生成（拼上下文→调用→引用），
  每段标出输入输出类型，以及"为什么 page 从第一步就必须在结构里"
- [docs/document-parsing.md](docs/document-parsing.md) —— **统一文档解析**：必答题「页码为什么
  会错位」（因为你在切分之后才去猜）、三格式产出对齐表、表格为何单独成块且必须从文字流摘掉、
  扫描件的两档判据、以及"清洗不许改写正文"这条可被测试断言的红线
- [docs/embedding.md](docs/embedding.md) —— **Embedding 层**：必答题「为什么必须归一化」
  （归一化后内积 == 余弦，实测 1.7e-17；忘了会让排序被向量长度污染——余弦 0.60 的短向量
  输给 0.15 的长向量）、手写余弦 vs numpy 对照、bge 的 512 维与 512 token 是两件事、
  query 指令前缀 A/B（hard 集 hit@1 +7.1pp）、API vs 本地三列对比、本地模型四项代价
- [docs/chroma-store.md](docs/chroma-store.md) —— **ChromaDB 持久化**：必答题「`distances` 在
  cosine 下是什么」（= 1 − 相似度，**越小越像**，范围 [0,2] 不是 [0,1]）、
  PersistentClient 必须显式给 path、metadata 字段规范、两种 id 的分工（内容派生 vs 位置派生）、
  100 条入库 + 10 条已知答案验收，以及一条被测试抓出来的 `index_text` 静默覆盖 bug
- [docs/rag-query-chain.md](docs/rag-query-chain.md) —— **RAG 问答链路**：必答题「`overlap` 解决
  什么」（防关键信息被切在边界；代价是冗余 9.4% + top_k 重复）、中文切分边界**对比 LangChain
  实测**（它 4/5 块停在半个词上）、metadata 继承四字段、引用约束三层（prompt/解析/校验）、
  越界编号必须可见、以及"阈值必须挂在 embedder 上"（全局 0.35 曾把正确命中的 0.247 拒掉）
- [docs/streamlit-ui.md](docs/streamlit-ui.md) —— **Web UI 主交付**：必答题「1.5 秒里检索占多少」
  （**9ms / 1128~2526ms = 0.36%~0.80%，不到 1%** → 优化检索对首 token 毫无帮助，W8 该动模型侧）、
  五个耗时数字、`retrieved` 事件必须在 `delta` 之前、参考来源可展开原文、四类健壮性、
  以及"模拟 TTFT 不能做分母"这个我自己踩过的坑
- [docs/design-decisions.md](docs/design-decisions.md) —— **六条决策记录**（每条都写代价），
  另加一节必答题（长上下文为何替代不了 RAG：成本线性 / lost in the middle / 无法更新与溯源）：
  ① 为何 RAG 而非微调 ② 为何本地 embedding 而非 API ③ 为何先 ChromaDB 而非 Milvus
  ④ 为何 500 字 + 50 重叠（**并明写"这两个数字都没有数据支撑"，待 W5 用矩阵替换**）
  ⑤ 为何 `page` 必须进 metadata（不能事后补，非分页格式不伪造页码）
  ⑥ 为何拒答阈值挂在 embedder 上而不是全局常量（hashing 的分布完全重叠）
- [docs/weekly/w1.md](docs/weekly/w1.md) —— **W1 总览**：先冻契约再写实现、
  5 个 handler 焊死错误形状、镜像 242→211→157 MB 的瘦身账本、
  以及"装完 Docker Desktop ≠ 引擎起来了"等四条机制级认知
- [docs/weekly/w2.md](docs/weekly/w2.md) —— **W2 总览**：三个必答题的实测答案、
  四次自我推翻（成本口径/单样本/tiktoken/reasoning 参数）、
  「测试能离线跑绿」的完整论证
- [docs/weekly/w3.md](docs/weekly/w3.md) —— **W3 周复盘**：五次判定/统计口径错误、
  三道自测错题（FC 谁执行 / 流式错误 / 哪些文件不能动）、
  以及 W4 开工清单（摘要延迟必须换 reasoning 档位）
- [docs/weekly/w4.md](docs/weekly/w4.md) —— **W4 周复盘（RAG 周）**：六个必答题实测答案汇总、
  **内存测量错了两次差点把部署结论做反**（tasklist CSV 含逗号 + launcher PID 不是被测进程）、
  拔网测试卡 90 秒的根因、五条本周学到的、W5 的三个可验证目标
- [docs/deploy-notes.md](docs/deploy-notes.md) —— **部署踩坑**：免费层内存实测
  （模型栈 527 MB vs 1 GB 上限）、为什么选 hashing 而非 ONNX、降级必须可见、
  以及"我无法创建线上链接"的诚实说明
- `learn/llm/01_params.md` —— 采样参数实测（temperature / seed / max_tokens / stop）
- `learn/llm/02_function_calling.md` —— Function Calling 实测与网关踩坑

## License

MIT
