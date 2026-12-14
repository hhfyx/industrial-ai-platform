# 黄浩锋简历

黄浩锋
男 | 21岁 | 15989527280 | 1792472354@qq.com
AI 应用开发实习生 | 期望城市：广州

## 个人优势

- 后端三件套实测派：MySQL 事务与乐观锁、Redis 分布式限流与锁、EXPLAIN 索引调优——每个数字都有失败实验做对照
- AI 工程化：RAG 全链路 + LangGraph Agent，120 条黄金集评测，成本对账抓出 45% 低估——AI 是不确定组件，确定性组件是兜底它的地基

## 专业技能

LLM 应用：RAG 全链路（切分实测、bge 向量、BM25+向量 RRF 混合、Cross-Encoder 精排）；评测体系（黄金集防泄漏、Recall@k / MRR、拒答三分类、LLM-as-judge + 人工校准 30/30）；Agent 工程（LangGraph 状态图、工具调用、检查点与人机中断）；模型接入（OpenAI 兼容 API、SSE 流式、重试降级、Token 成本对账）

后端与数据：MySQL 5 表设计与事务一致性——20 并发 approve 恰好 1 成功 19 拒绝；EXPLAIN 索引调优实测 filesort→索引倒扫 27 倍；隔离级别双 session 实证；Redis 分布式限流 Lua 原子化——双进程共享配额 30/40；分布式锁 SET NX EX 加 Lua 校验释放；JWT 双 token 认证验签 0.041ms；所有权越权矩阵全 403

工程：Python（asyncio / Pydantic v2 / FastAPI）、Docker 含 GPU 直通与多实例 nginx 编排、GitHub Actions、pytest 1500+ 条测试、ruff + pre-commit

算法：PyTorch、SD + LoRA 微调、YOLO、OpenCV

## 教育经历

广州城市理工学院　本科　人工智能　2023-2027

专业排名: 前5%
主修课程: 数据结构、Python、自动控制理论、计算机视觉、图像处理

## 项目经历

**合同审批模块——MySQL 深水区与安全闭环　作者　2026.12**

github.com/hhfyx/industrial-ai-platform/blob/main/docs/module-contract-approval.md
MySQL 8 / SQLAlchemy 2.0 / Alembic / Redis / FastAPI

企业审批业务全链路：5 表建模、5 态状态机纯函数、金额阈值路由两级审批；单事务改三表 + expected_version 校验；Redis 分布式限流与分布式锁；EXPLAIN 索引调优；JWT 双 token 认证；所有权越权矩阵。

- **事务与并发**：单事务改三表——20 并发 approve 恰好 1 成功、19 个 409、审计日志只多 1 条（MySQL 活体测试）；对照实验证明真并发——串行 409 的 message 读到新快照，并发 19 人全是同一瞬间
- **Redis 分布式**：固定窗口限流 Lua 原子化，双进程共享配额恰好 30——本地桶超发 40；分布式锁误删事故可复现并修复为 uuid token + Lua 校验释放；nginx 轮询双实例压测，限流/缓存/锁三项跨实例共享逐条实测
- **MySQL 深水区**：10 万行真实分布造数；EXPLAIN 实测 filesort→索引倒扫 16.3→0.6ms、覆盖索引 110→0.7ms；慢查询日志常开压测 7405 请求零真慢查询；隔离级别双 session 实证快照读 vs 当前读、间隙锁阻塞 2s
- **安全闭环**：JWT + bcrypt 双 token 认证，验签实测 0.041ms/次——双实例压测 P95 变化 <5%；登录限流 5 败锁 15min；所有权越权矩阵全 403 红测试先行；SQL 注入防线与越权防线正交

**文档知识库 RAG 平台——检索→Agent→可观测　作者　2026.09-2026.11**

github.com/hhfyx/industrial-ai-platform
Python / FastAPI / LangGraph / bge / ChromaDB / Streamlit / Docker

从零构建“切分→混合检索→精排→引用生成”全链路并服务化，自建 120 条黄金集完成量化评测与失败归因；公网 demo 在线。

- **评测体系**：120 条黄金集（80 事实/20 多跳/20 拒答），题源来自 13 份未参与调参的文档；Recall@5 56.0%、MRR 0.427；答案正确率随检索命中层数单调衰减 67%→38%→15%——检索质量决定生成上限
- **四层消融**：精排 +17.5pp 但延迟 119ms→17.5s（×147）；混合检索 −5pp；对照全部 p>0.05，不显著即不上线
- **Agent 层**：LangGraph 四工具+检查点+人机中断（副作用恰好一次）；20 任务评测 5 轮成功率 70%–100%；6 个不可完成任务编造 0 例
- **可观测**：trace 三级埋点（12 span/请求）+逐笔成本账本——对账抓出 LLM 入口漏埋、成本低估 45%；MCP Server 五道闸，5 条攻击全拒

**缺陷图像生成服务——SD+LoRA·异步队列　作者　2026.04-2026.06**

github.com/hhfyx/industrial-ai-platform/blob/main/docs/README-generator.md
Python / FastAPI / diffusers / PEFT / Docker GPU 直通

缺陷检测数据集增广：YOLO 裁剪 3,323 张、6 类切片，SD1.5 加每类 LoRA 适配器（2.18M 参数，基座冻结），异步队列单 worker 保护 GPU。

- **训练提速 126×**：VAE 预计算 latent 落盘缓存，单步 39s→0.31s、显存 13GB→7GB（训练卡实测）
- **推理实测**：RTX 4050 6GB·FP16·512² 约 5.0s（两轮 4.87–5.00s）；batch=4 吞吐反降 15–19%，两轮复现——6GB 卡 batch 化不划算
- **异步化**：提交接口 P50 4.2ms（202+task_id+轮询）vs 同步阻塞 ~5s；GPU 镜像 12.8GB，权重 0 字节进镜像
