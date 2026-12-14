# 黄浩锋简历 · 模板风格版

> 版式基准：桌面模板——技能一段流、项目双列时间轴、全文无括号。
> 数字出处：backend-month.md 台账。

黄浩锋
男 | 21岁 | 15989527280 | 1792472354@qq.com
AI 应用开发 | 期望城市：广州

个人优势

- 后端三件套实测派：MySQL 事务与乐观锁、Redis 分布式限流与锁、EXPLAIN 索引调优——每个数字都有失败实验做对照
- AI 工程化：RAG 全链路 + LangGraph Agent，120 条黄金集评测，成本对账抓出 45% 低估

专业技能

LLM 应用：RAG 全链路（切分实测、bge 向量、BM25+向量 RRF 混合、Cross-Encoder 精排、上下文压缩）；评测体系（黄金集防泄漏、Recall@k / MRR、拒答三分类、LLM-as-judge + 人工校准 30/30）；Agent 工程（LangGraph 状态图、工具调用、检查点与人机中断）；Prompt 工程；模型接入（OpenAI 兼容 API、Function Calling、SSE 流式、重试降级、Token 成本对账）
后端与数据：MySQL（SQLAlchemy 2.0、Alembic、单事务三表一致性——20 并发 approve 恰好 1 成功 19 拒绝；EXPLAIN 索引调优实测 filesort→索引倒扫 27 倍；隔离级别双 session 实证——快照读 vs 当前读、间隙锁）；Redis（分布式限流 Lua 原子化——双进程共享配额 30/40、分布式锁 SET NX EX 加 Lua 校验释放、二级缓存 TTL 抖动加熔断）；JWT 认证（bcrypt 双 token、验签 0.041ms、登录限流 5 败锁 15min）；所有权越权矩阵测试全 403
工程：Python（asyncio / Pydantic v2 / FastAPI）、Docker 含 GPU 直通与多实例 nginx 编排、GitHub Actions、pytest 1500+ 条测试、ruff + pre-commit
算法：PyTorch、SD + LoRA 微调、YOLO、OpenCV

教育经历

广州城市理工学院　本科　人工智能　2023-2027

专业排名: 前5%
主修课程: 数据结构、Python、自动控制理论、计算机视觉、图像处理

项目经历

合同审批模块——MySQL 深水区与安全闭环　作者　2026.12

github.com/hhfyx/industrial-ai-platform/blob/main/docs/module-contract-approval.md
MySQL 8 / SQLAlchemy 2.0 / Alembic / Redis / FastAPI

企业审批业务全链路：5 表建模（金额分存整数、version 乐观锁、审计日志只增不改）、5 态状态机纯函数、金额阈值路由两级审批；单事务改三表 + expected_version 校验，20 并发 approve 恰好 1 成功、19 个 409、审计日志只多 1 条；Redis 分布式限流双进程共享配额恰好 30，分布式锁 uuid token + Lua 校验释放；EXPLAIN 实测 filesort→索引倒扫 16.3→0.6ms、覆盖索引 110→0.7ms；JWT 双 token 认证验签 0.041ms/次；所有权越权矩阵全 403。

• 事务与并发：审批在一个事务里改节点、主表、审计日志三张表——20 并发 approve 恰好 1 成功、19 个 409、日志只多 1 条，MySQL 活体测试；对照实验证明真并发——串行第 2 次的 409 message 读到新快照，并发 19 人的 message 全是同一瞬间
• Redis 分布式：固定窗口限流 Lua 原子化，双进程共享配额恰好 30——本地桶超发 40；分布式锁误删事故可复现——A 超时误删 B 的锁导致 C 破互斥——修复为 uuid token + Lua 校验释放；nginx 轮询双实例压测，限流/缓存/锁三项跨实例共享逐条实测
• MySQL 深水区：10 万行真实分布造数；EXPLAIN 实测 filesort→索引倒扫 16.3→0.6ms、覆盖索引 110→0.7ms；慢查询日志常开压测 7405 请求零真慢查询——热点路径全部走索引；隔离级别双 session 实证快照读 vs 当前读、间隙锁阻塞 2s
• 安全闭环：JWT + bcrypt 双 token 认证，验签实测 0.041ms/次——双实例压测 P95 变化 <5%；登录限流 5 败锁 15min；所有权越权矩阵全 403 红测试先行；SQL 注入防线与越权防线正交

文档知识库 RAG 平台——检索→Agent→可观测　作者　2026.09-2026.11

github.com/hhfyx/industrial-ai-platform
Python / FastAPI / LangGraph / bge / ChromaDB / Streamlit / Docker

从零构建“切分→混合检索→精排→引用生成”全链路并服务化（鉴权/限流/缓存/双容器编排），自建 120 条黄金集完成量化评测与失败归因；公网 demo 在线，免费层降级为字面检索，降级显式可见。

• 检索与生成：递归切分（chunk 500/50，约 1.2k 块），bge 向量+BM25 RRF 融合+可选精排/压缩（实测后默认关闭）；答案强制带 [n] 引用并原文高亮，引用编号双向校验、上下文近重复去重
• 评测体系：120 条黄金集（80 事实/20 多跳/20 拒答），题源全部来自 13 份未参与调参的文档，机器门禁防跨集泄漏；Recall@5 56.0%（事实 66.2%/多跳 15.0%）、MRR 0.427（judge 三档校准一致率 30/30）；答案正确率随检索命中层数单调衰减 67%→38%→15%——检索质量决定生成上限
• 四层消融严格累加：精排 +17.5pp 但延迟 119ms→17.5s（×147，同集同配置 p50 相比）；混合检索 −5pp 用“两路候选独有占比 86%、RRF 偏好共识”解释“加上就好”的直觉为何失效；对照全部 p>0.05，不显著即不上线
• Agent 层（LangGraph）：四工具+Sqlite 检查点+人机中断（副作用恰好一次）；自建 20 任务评测集（判据冻结），5 轮成功率 70%–100% 区间（降级计入失败），6 个不可完成任务编造 0 例；预算-成功率曲线实测拐点 10k
• 可观测：trace 三级埋点（12 span/请求）+逐笔成本账本+聚合对账——对账抓出自己埋的两个真缺口（一处 LLM 入口漏埋点，成本低估 45%）；MCP Server 五道闸路径安全，5 条攻击全拒

缺陷图像生成服务——SD+LoRA·异步队列　作者　2026.04-2026.06

github.com/hhfyx/industrial-ai-platform/blob/main/docs/README-generator.md
Python / FastAPI / diffusers / PEFT / Docker GPU 直通 / SD1.5

给缺陷检测数据集做数据增广：产线大图 YOLO 裁剪出 3,323 张、6 类缺陷切片，SD1.5+每类别一个 LoRA 适配器（只训练 2.18M 低秩参数，基座冻结），FastAPI 封装为同步+异步端点，单 worker 串行保护 GPU。

• 训练提速（126×，口径完整）：初始实现每步在线 VAE 编码→改为一次性 VAE 预计算全部 latent 缓存盘，单步 39s→0.31s、每 epoch 19.5h→17min、显存 13GB→7GB（训练卡 11GB+ 档实测）
• 推理实测（消费级显卡口径）：RTX 4050 6GB·FP16·steps=25 下单张 512² 约 5.0s（两轮 4.87–5.00s）、显存 2.81GB；batch=4 吞吐反降约 15–19%（反直觉结论，两轮复现），6GB 卡上 batch 化不划算
• 异步化收益（架构，不是 GPU 加速）：提交接口 P50 4.2ms（202+task_id+轮询）vs 同步阻塞 ~5s；GPU 单 worker 串行+参数级幂等复用（重复请求 0 GPU 占用）；部署实测 GPU 镜像 12.8GB，权重 0 字节进镜像，docker history 逐层验证
