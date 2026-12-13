# 后端月台账（B1：合同审批模块）

> **本文就是 B1 的验收物**：简历/README/60 秒稿里要用到的每一个数字，都在这张表里带
> n、口径、复现命令与处理决定。格式沿用 `docs/w14-number-ledger.md`（处理四档：
> 保留 / 改保守 / 删 / 补测）。
> 复现命令全部在仓库根目录执行；MySQL 容器前提见各行。

---

## 〇、能力闭环图（B3 收官总览，面试直接画）

```
连接层（async engine, pool_pre_ping, NullPool@测试）
   │
表设计（5 表 + users；分存整数金额 / version 乐观锁 / 审计只增不改）
   │ Alembic 迁移 0001→0002→0003（up/down 双向闭环，FK/索引坑全踩过）
   │
状态机（纯函数 5 态 7 迁移）──► 事务（单事务三表 + 行锁 + 乐观锁）
   │                              │
   │                              ├── 20 并发 approve：1 成功 19×409，日志只多 1 条
   │                              └── 故障注入：三表全回滚
   │
Redis（B2）──► 分布式限流（Lua 原子窗口，30/40 → 30/30）
   │         ├► 分布式锁（uuid token + Lua 释放，误删事故可复现→修复）
   │         └► 二级缓存（L1 LRU + L2 共享，TTL 抖动 + 熔断）
   │
MySQL 深水区（B3）──► 10 万行造数（真实分布：状态 20/30/40/8/2、金额对数）
   │                 ├► EXPLAIN：filesort→Backward scan 16.3→0.6ms、
   │                 │   覆盖索引 110→0.7ms、最左前缀三实证（含 8.0 skip scan）
   │                 ├► 隔离级别：双 session 快照读/当前读/间隙锁全实证
   │                 └► JWT 认证（bcrypt+双 token）──► 所有权校验（403 矩阵）──► 越权闭环
   │
双实例部署（nginx 轮询）──► 三基线压测（W12/B2/B3 并排，JWT 开销实测 0.041ms）
```

**三基线压测对比**（A3：50 并发检索-only，同脚本同参数；§6.5 详表）：

| 基线 | 请求 | 稳态 QPS | P50 | P95 | P99 |
| --- | --- | --- | --- | --- | --- |
| W12 单实例（v1.3，无 biz） | 12178 | 67.8 | 3 | 8 | 13 |
| B2 单实例（v2.2 镜像，直连） | 11356 | 52.6* | 53 | 65 | 82 |
| B2 双实例（nginx 轮询） | 11422 | 54.0* | 53 | 61 | 68 |
| B3 双实例+JWT+10 万行 | 7405 | 51.4* | 53 | 62 | 68 |

\* B2/B3 的 QPS 被客户端到达率限制（wait 0.4–0.6s × 50 用户 ≈100 上限，
实测 ~52 与实例数无关）；W12 的 67.8 是同到达率下更短的客户端等待窗。
**JWT 开销实测 0.041ms/次验签**（2000 次平均）——预期"P95 变化 <5%"
成立：B3 vs B2 双实例 P95 61→62ms（+1.6%）、P99 68ms 持平、QPS 54→51.4
（-4.8%，全部 <5% 阈值）。10 万行后的慢查询在哪：慢日志
（long_query_time=0.2 + not_using_indexes=ON）压一轮 **零条 >0.2s**——
热点路径全部走索引（EXPLAIN 实验预测与实测一致：只有 log_queries_
not_using_indexes 抓到的全扫描形态，Q1 LIKE '%x%' 与 Q3 全表聚合）。

---

## 一、Gate 验收总览（2026-11-30 逐条活体复跑）

| # | 验收项 | 结果 | 复现 |
| --- | --- | --- | --- |
| 1 | MySQL 8 容器 healthy（3307），5 表由 `alembic upgrade head` 创建 | ✅ | `docker inspect biz-mysql --format '{{.State.Health.Status}}'` + `docker exec biz-mysql mysql -ubiz -pbiz_dev biz_contracts -e 'SHOW TABLES'` |
| 2 | 21 条状态机测试（合法/非法 409） | ✅ 21 passed | `.venv\Scripts\python.exe -m pytest tests/test_contract_state.py` |
| 3 | 真实 API 全链路 draft→submit→approve×2 | ✅ 200/200/200，request_id 回显 | 见 §二 #3 |
| 4 | **20 并发 approve：恰好 1 成功 + 19×409 + 日志只多 1 条** | ✅ 真实 HTTP 复现：`200x1, 409x19`，logs=2（1 submit + 1 approve） | 见 §二 #4 |
| 5 | 报表 JSON 聚合 + CSV 导出 | ✅ `Content-Type: text/csv; charset=utf-8` | `GET /api/v2/reports/contracts(.csv)` |
| 6 | `approval_logs` 留痕（submit/approve 各一条） | ✅ | `SELECT action, actor, from_status, to_status FROM approval_logs` |

---

## 二、数字台账（简历/README 引用的每一个数）

| # | 指标 | 值 | n / 口径 / 配置 | 复现 | 可信度 | 处理 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 全量测试 | **1463 条全绿** | `pytest -q`；含 74 条 biz 专项（DB 测试需容器在跑） | `.venv\Scripts\python.exe -m pytest -q` | 高 | 保留 |
| 2 | biz 专项测试 | **74 条 / 9.9s** | 8 个文件：状态机 21 + 路由 7 + 并发 4 + 并发证明 6 + 路径 7 + API 契约 8 + v2 鉴权限流 17 + 幂等报表 4 | 上表 #2 同款逐文件跑 | 高 | 保留 |
| 3 | 全链路时序 | submit(v1) → approve(v2, 仍 pending) → approve(v3, approved) | 两级合同 ≥10 万分；`HT-GATE-001` 实录 | `uvicorn app.main:app --port 8901` + §一 #3 的 5 个 curl | 高 | 保留 |
| 4 | 20 并发分布 | **200×1 + 409×19**（全部 VERSION_CONFLICT） | 真实 HTTP（PowerShell Start-Job 20 个进程）；非 TestClient 模拟 | `tests/test_approve_concurrency.py::test_concurrent_approve_only_one_wins`（服务内）+ Gate 4 脚本（HTTP 层） | 高 | 保留（两层证据） |
| 5 | 纯函数测试耗时 | **28 条 / 0.16s** | 无 DB、无网络；状态机 21 + 路由 7 | `.venv\Scripts\python.exe -m pytest tests/test_contract_state.py tests/test_approval_rules.py -v --no-header` | 高 | 保留 |
| 6 | 表数 / 迁移 | 5 表 + alembic_version；0001 (head) | customers/contracts/approval_nodes/approval_logs/idempotency_keys | `alembic current` + `alembic check`（零漂移） | 高 | 保留 |
| 7 | 代码量 | service 499 行 / models 219 行 / contracts 路由 158 行 | 方案估的 1200 行总量，实际落点一致 | `Get-Content app\biz\service.py | Measure-Object -Line` | 高 | 保留 |
| 8 | FK 三连 | 1452 / 1062 / 1451 | 孤儿合同、重复单号、删除被引用客户，全部被 MySQL 原生拒绝 | `tests/test_fk_enforced.py` | 高 | 保留 |

---

## 三、坑清单（每条都有失败证据与修复 commit）

| # | 坑 | 现象 | 根因 | 修复 | commit |
| --- | --- | --- | --- | --- | --- |
| 1 | **响应快照早于副作用** | reject 后客户端拿到的节点还是 waiting，DB 里已 skipped | `_skip_waiting_nodes` 排在 `_apply`（落库+快照）之后 | 副作用挪到 `_apply` 前，同事务内 | `9d2d5d6` |
| 2 | **终态 approve 返回 500** | 对 approved 合同补刀 → `NO_PENDING_NODE(500)` | `_decide_is_last` 跑在状态机之前，终态无 waiting 节点 | `transition()` 合法性探针先行 → 409 | `2acac74` |
| 3 | **幂等并发裸 500** | 并发同 key 撞唯一约束泄 IntegrityError | docstring 承诺了转 409，代码没写 | `except IntegrityError → 409 IDEMPOTENCY_IN_PROGRESS` | `2acac74` |
| 4 | **MySQL 1553** | downgrade 报 `needed in a foreign key constraint` | FK 子表外键列依赖的索引不能单独 DROP | 迁移里先 `drop_constraint` 再删索引 | `878fc64` |
| 5 | **迁移中断残局** | 重跑 downgrade 报 1146 表不存在 | alembic DDL 非事务，首次失败留半残库 | 清库重来 + downgrade 写成可重入顺序 | `878fc64` |
| 6 | **固定 key 测试残留** | 幂等测试 `replayed_1 is False` 全红 | 库里留着上次跑剩的 idempotency_keys | autouse TRUNCATE 夹具（测试隔离性） | `64a16c9` |
| 7 | **load_dotenv 污染** | `test_wiring` 缺 key 启动炸的防线失效 | 全量 .env 注入把 LLM_API_KEY 灌进 os.environ | 只注入 `BIZ_*` 前缀（load_biz_env） | `c862194` |
| 8 | **索引名漂移** | `alembic check` 报 3 处假差异 | `index=True` 默认名 `ix_*` ≠ 迁移自定义名 | 元数据显式声明迁移同名索引 | `878fc64` |

---

## 四、「真并发证明」（面试考点，本模块最值钱的一段）

**问题**：1 成功 19×409 的分布，串行慢速执行同样能产出——怎么证明测试是真的并发？

**答案（三层证据，`tests/test_concurrency_proofs.py` 落地）**：

1. **物理前提**：引擎 `pool_size=25 ≥ 20`，连接不构成排队瓶颈；
2. **对照实验**：串行逐个用同一 `expected_version` approve，第 2 次也 409——但 message 是
   「当前 version=2，你提交的是 1」（读到**新**快照）；并发 19 人全是「当前 version=1，
   你提交的是 1」（读到**同一**瞬间）。message 里的版本差就是重叠执行的铁证；
3. **原子性旁证**：日志只多 1 条——19 个失败事务全部回滚，只有真事务冲突才有这种分布。

写对照实验时的预期曾被实测打脸（原以为串行第 2 次报 INVALID_STATE_TRANSITION，
实际报 VERSION_CONFLICT——版本校验先于状态机），如实记录进测试 docstring。

---

## 五、B2 预习（Redis Streams，只读）

- 已读文档目录：`docs/caching.md`（缓存三层）；Streams 目录待建。
- **预埋判断题（B2 开工前必须能答）**：
  1. 什么场景**不该**用 Redis Streams：单次请求内的任务编排（用 asyncio 原语）；
     需要 ACID 跨存储事务（用数据库）；消费组语义用不上的 pub/sub 场景（用 Channel）。
  2. Streams vs List：Streams 有消费组 + ACK + ID 序，List 只有阻塞弹出。
  3. 本项目预埋点：Agent 任务队列（`app/api/v2/agent_tasks.py` 目前内存队列），
     多 worker 横向扩展时才是 Streams 的用武之地——单进程内不引入。

### 5.0 B2 Gate 总览（2026-12-03 收官复跑，全部活体）

| # | 验收项 | 结果 | 复现 |
| --- | --- | --- | --- |
| 1 | 双容器 healthy（mysql+redis）+ 5 表迁移 head | ✅ | `docker ps` + `alembic current` |
| 2 | biz/B2 测试 103 条 | ✅ 18.1s | pytest（14 个测试文件） |
| 3 | 双实例验证三连（限流/缓存/锁） | ✅ | `python -X utf8 scripts/experiment_dual_instance.py` |
| 4 | 双进程限流 30 配额 | ✅ 30/40 | `python -X utf8 scripts/experiment_redis_limiter.py 30 20` |
| 5 | 锁事故复现 + 正确版对照 | ✅ | `pytest tests/test_distributed_lock.py` |
| 6 | 全量回归 | ✅ **1489 条** | `pytest -q`（BIZ_DB_URL 指向容器） |
| — | 失败实验（教学资产） | ✅ 40/30 超发 | `python -X utf8 scripts/experiment_local_buckets.py 30 20` |

### 5.1 五结构盘点表（B2 Day1，2026-12-01）

> 每行标注"对应本项目哪个场景或为什么不用"——结构不是背出来的，
> 是对着自己的需求一个个掂量过的。

| 结构 | 惯用场景 | 本项目的对应 / 不用的理由 |
| --- | --- | --- |
| **string** | 缓存、计数器、锁值 | ✅ **三个都对应**：限流令牌计数（W12 内存桶的 Redis 化，周三）、缓存层（`docs/caching.md` 三层的 L1 之外再加一层分布式缓存）、分布式锁值（多实例部署时的单例保护）。INCR 原子计数是限流的核心原语 |
| **hash** | 对象字段（一次读写整对象的部分字段） | ⚠️ 备而不用：当前限流/缓存只需要扁平 string；若做"每 key 限流元数据"（窗口起点、配额）可上一个 hash 字段一性质，但 string + JSON 足够时不引入第二种结构 |
| **set** | 去重、白名单 | ⚠️ 一个真实候选：`PLATFORM_API_KEYS` 目前从环境变量读（进程内 list），多实例部署时改 Redis set 才能让运维不重启加 key——但单实例下"重启才能生效"是可接受的运维约束，**不为炫技引入** |
| **zset** | 排行榜、延迟队列 | ❌ 本项目无排行榜；延迟队列场景（重试退避）目前用 asyncio 原语 + 指数退避解决，跨进程才需要 zset 轮询——与 Streams 同一条判断线（见上） |
| **stream** | 事件流、消费组 | ❌ 周五专门写判断：单进程内 asyncio 队列够用，多 worker 才升级（`agent_tasks.py` 的演进路径） |

**Redis 持久化选择（compose 里 AOF 不开的理由）**：本模块 Redis 的数据全部
可从 MySQL 重建——限流计数丢了重新计数即可，不存在"必须恢复"的状态。
RDB 默认快照是最便宜的选项；生产口径看"能接受丢多少秒"：
RDB 丢分钟级、AOF everysec 最多丢 1 秒，丢了也无害的数据选最便宜的。

### 5.2 认知实验记录（Day1，2026-12-01，biz-redis 容器内实测）

```
INCR b2:demo:counter ×3  →  1, 2, 3        （INCR 原子自增，返回新值）
TTL b2:demo:counter      →  -1             （-1 = 没有 TTL，永不过期！）
TYPE b2:demo:counter     →  string
对照：SETEX b2:demo:temp 60 "..." → TTL = 60（正数 = 还剩多少秒活）
```

**亲眼看到的结论**：INCR 这类命令**不会**自动带 TTL——key 一旦创建就是永生的，
除非显式 SETEX/EXPIRE。这不是知识，是 `TTL` 返回 -1 那一行的冲击。
**周三限流 TTL 竞态的铺垫**：限流窗口 key 忘记设 TTL = 计数器永不归零 =
所有用户永久 429；而"先写后补 TTL"在两步之间崩溃 = 窗口永生（竞态窗口）。
今天实验里 -1 的那行，就是那个 bug 的样子。

### 5.3 分布式限流（B2 Day3，2026-12-01）

**失败实验先行**（`scripts/experiment_local_buckets.py`，可复跑）：两个 python
进程各起内存桶打 20 发、配额 30 → **总放行 40，超发 10 发**。配额变成了
"每实例配额"——这就是分布式限流存在的理由，也是"单机桶在多实例下失效"的
活体证据。

**实现**（`app/biz/redis_limiter.py`）：固定窗口计数器（INCR + EXPIRE），
**Lua 原子化**——INCR 与 EXPIRE 在一个脚本里，"INCR 后崩溃 → key 无 TTL
永生"的竞态物理消失；`ttl == -1 → PEXPIRE` 自愈分支让历史残留的永生键
被下一次请求修复（周一 TTL=-1 实验的闭环）。

**双进程验收**（`scripts/experiment_redis_limiter.py`）：两真进程共享 Redis
计数 → **总放行恰好 30**（20+10），进程 2 拿到诚实 Retry-After=59.3s
（从 PTTL 读窗口剩余——"按它退避必过"契约保持）。

**取舍**：固定窗口 vs 令牌桶——固定窗口在窗口边界允许 2x 突发（旧窗口尾 +
新窗口头）；本模块限流是防挤兑不是精确计费，边界突发无害，换来的是竞态面
小一个量级。全局拒绝不退回 key 计数（与令牌桶的差异，固定窗口不退计数）。

**测试教训**：Redis 可达时中间件真走分布式计数，而 `reset_rate_limiter`
只清内存桶——v2 契约测试被跨测试残留计数打爆（6 条红）。修法：
conftest autouse 清分布式单例 + `b2:test` 前缀键隔离。**分布式状态
（Redis 键）不会因为 Python 单例 reset 而消失**——这是共享存储进测试
的第一课。

### 5.4 分布式锁（B2 Day4，2026-12-03）

**事故复现先行**（`tests/test_distributed_lock.py::test_broken_lock_deletes_someone_elses_lock`）：
错误版（SET NX EX 抢锁 + 释放直接 DEL）的完整事故链——A 持锁 → A 业务超 TTL
→ 锁自动过期 → B 抢到 → A 执行完 DEL → **删掉的是 B 的锁** → C 也能抢进来，
互斥失效。1 秒 TTL 压缩真实时间轴，每一帧可复现。

**正确版**：锁值 = uuid token；释放 = Lua「GET == ARGV[1] 才 DEL」，
校验+删除原子化——A 的 token 与 B 不同，Lua 比对失败拒绝删除。
误删场景消失（同一事故时序换正确版，B 的锁安然无恙）。

**细节三件（取舍都写明了）**：

1. **TTL 防死锁**：持锁进程崩溃 → 无人 DEL → 锁靠 TTL 自动过期自愈。
   没有 TTL 的锁 = 一次崩溃永久锁死（INCR 无 TTL 永生的同款教训）。
2. **watchdog 续期**：业务比 TTL 长时需要后台续命（Redisson 思路：独立线程
   每 TTL/3 续一次）。本项目选**简单版**：「业务上限 < TTL」纪律
   （定时任务执行上限 10s，锁 TTL 30s）。取舍理由：watchdog 引入后台线程
   与「续期失败算谁的」新竞态面，单任务单持锁者场景下复杂度不划算。
3. **可重入不做**：可重入需要「锁值记持有者 + 计数」。本模块的锁保护
   "同一定时任务不被两实例同时跑"，持锁者天然唯一、无递归抢锁路径——
   为不存在的需求上计数结构是负资产。

**互斥验收**：两协程抢锁恰好 1 成功 1 失败（失败方 acquire 无循环无重试，
快速返回不忙等）；100 协程抢同一把锁恰好 1 个赢家。

### 5.5 锁的应用 + 三防病关系表 + 边界判断（B2 Day5，2026-12-03）

**真实应用**：双实例下防同一 Agent 任务被两个 worker 重跑——
任务领取时 `acquire_task_lock(client, task_id)`（`SET lock:task:{id} NX EX`），
抢到的才执行，未抢到的立即返回 None（不忙等不阻塞）。
实现从测试提升到 `app/biz/distributed_lock.py`（测试不再自带实现，
测试引用实现才证明实现可用）。

**三层防病关系表（面试高频，三者防三种不同的病）**：

| 机制 | 防的病 | 时间尺度 | 载体 | 本项目落点 |
| --- | --- | --- | --- | --- |
| **分布式锁** | **重复开始**（两个 worker 同时领同一任务） | 秒级 TTL——执行权是短暂的 | Redis `SET NX EX` + Lua 释放 | `app/biz/distributed_lock.py`（B2） |
| **幂等键** | **重复副作用**（同一副作用被执行两次） | 永久——幂等账本只增 | MySQL `idempotency_keys` 唯一约束（B1） | `ContractService._run_idempotent` |
| **乐观锁** | **提交点冲突**（两个写并发提交，后写覆盖先写） | 事务瞬间——version 校验一次 | `contracts.version` 行级比对（B1） | 20 并发 approve 只 1 成功 |

**两层都要**（Day5 分层测试的证据）：锁失效（超时/崩溃）后幂等键仍挡住
重复副作用——锁防"重复开始"，幂等防"重复副作用"，任何一层单独存在
都有它的失效窗口，叠加才是完整防线。

**何时不该用 Redis（B2 收官判断，周五预埋题的答案）**：

1. **单实例且无扩展计划** → 内存桶更简单。W12 的内存令牌桶在单实例下
   语义完全正确，Redis 版带来的是"多一个要监控的组件"而不是功能。
   升级触发器只有一个：真的部署第二个实例。
2. **需要强事务** → Redis 无回滚。跨存储的原子性（改 MySQL 三张表 +
   写 Redis 缓存）只有 MySQL 事务能保证；B1 审批事务"三表同生共死"
   靠的是 `session.begin()`，Redis 给不了这个。缓存可以降级、限流可以
   fail-open，恰恰因为它们不在事务真相源里。
3. **大 value / 复杂查询** → 别拿 Redis 当主库。value 上限 512MB 是
   理论值不是用法建议；没有二级索引、没有 JOIN、没有 SCAN 之外的
   查询语义。真相源放 MySQL（B1 的 5 表），Redis 只放可重建的衍生数据。
4. **Redis Streams 本项目不用**：单机 asyncio.Queue 够用（Agent 任务
   队列是进程内的），引入 Streams = 多一个运维面（消费者组、ACK、
   pending 重投递）零收益。升级触发器：真的部署多 worker 横向扩容。
   **判断句式**：先问"谁是第二个消费者"，答不出就不上 Streams。

### 5.6 双实例部署 + 压测对比（B2 周六，2026-12-03，本周招牌）

**编排骨架**（`docker-compose.biz2.yml` + `deploy/nginx-b2.conf`）：
api1/api2 跑同一镜像 `industrial-ai:v2.2`（B1+B2 代码，镜像重建才装进 biz 模块——
第一次部署用的 v1.3 是 W12 的镜像，容器里根本没有 `app/biz/`，验证三连自然
全挂，这是"部署产物与代码库脱节"的活体教训），nginx upstream 轮询，
两副本共享 biz-redis(6380)/biz-mysql(3307)。

**双实例验证三连**（`scripts/experiment_dual_instance.py`，全部证据化）：

| # | 验证 | 证据 | 结果 |
| --- | --- | --- | --- |
| ① | 限流共享 | api1 打 3 发 + api2 打 2 发，同 key 指纹 → 共享计数键 `b2:rl:v1:key:{fp}` = **恰好 5** | ✅ |
| ② | 缓存共享 | api1 写 query → api2 命中同一 hits（L1 互不可见，L2 是共享真相） | ✅ |
| ③ | 锁互斥 | 同 task_id 两实例抢 → 恰好一个拿到 token | ✅ |

**实验教训两条**：① 第一版脚本拿宿主机默认配额（6）去等容器的 429，而容器
压测日配额是 1000（PLATFORM_KEY_QPS=500×2s）——**验证实验别去探测服务端
配置，直接读共享存储的实况**（改读 Redis 计数键）；② 部署前先确认镜像
里有你的代码（`docker exec ls /app/app/biz`），别拿"healthy"当"代码在"。

**压测对比（A3 档：50 并发检索-only 3 分钟，同脚本同参数）**：

| 口径 | 单实例（直连 8111） | 双实例（nginx 8120 轮询） |
| --- | --- | --- |
| 请求总数 | 11356 | 11422 |
| 失败 / 429 | 0 / 0 | 0 / 0 |
| 稳态 QPS | ~49.8（max 68.1） | ~51.5（max 68.5） |
| 客户端 P50 / P95 / P99 | 53 / 65 / 82 ms | 53 / 61 / 68 ms |
| 服务端 elapsed P50（X-Elapsed-Ms） | **49 ms** | **5 ms** |

**归因：QPS 为什么不是 2 倍？（必答问题的实测版）**

实测答案：**QPS 根本没被服务端决定**。locust 的 wait_time 是
between(0.4, 0.6)（平均 0.5s），50 用户的理论到达率上限 = 100 QPS；
实测稳态 ~50 是**爬坡 + 用户思考时间的结果**，两轮都在"喂多少处理多少"
状态（0 失败 0 排队）——瓶颈在**压测客户端的到达率**，不在实例数。
服务端真实处理能力（elapsed 5ms/请求）理论上限远高于此。

也就是说，这次对比测出的是**到达率受限形态**，不是**容量上限形态**。
真正的容量对比要么去掉 wait（固定每秒注入 N 发），要么加用户数直到
延迟抬头——那是 G4"流量翻 10 倍哪里先坏"的正题。

**仍然有价值的差异（同为到达率受限，P99 的 82→68ms 收敛）**：
单实例尾部（P99 82ms）比双实例（68ms）长——单实例把 GC/协程调度抖动
自己扛，双实例的轮询把抖动摊薄。这符合"横向扩容改善尾部而非均值"
的一般规律，但一次采样不足为证，标注为方向性观察。

**服务端 elapsed 5ms vs 49ms 的解释**（谨慎，不是结论）：双实例轮询
路径上每请求的 Redis 命令（限流 2 次 + 缓存读写）把"首次检索"摊到
L2 命中为主，单实例直连时进程内 L1 已热、L2 命中率分摊后部分请求
回源——量级差异来自缓存状态不同，不来自"双实例更快"。这正是
"对照实验必须同预热状态"的反例教材（W12 周四的热缓存策略这次没做好
——两轮各自预热了 10 条 query，但 50 用户的随机池分布不同）。

---

## 六、周复盘（11-23~11-29 复验周）

**节奏**：7 天清单全部按「盘点缺口 → 补齐 → 活体验收 → 提交」推进，没有一天是纯文档日——
每天至少一条活体验收（测试/Gate/真实 HTTP）。

**数字**：基线 1445 → 收官 1463（+18：FK 三连 3、契约 2、路径 7、并发证明 6）；
8 个 commit（`c862194`/`878fc64`/`64a16c9`/`9d2d5d6`/`2acac74` + 文档）；
修出 **4 个真 bug**（响应快照早于副作用、终态 500、幂等并发裸 500、1553 downgrade）。

**方法教训**（可迁移到 B2）：
1. **"已收口"≠"已验证"**：11-20 的模块验收 6 条写着达成，但 reject/cancel/revise
   三条路径零测试、幂等并发兜底 docstring 与代码不符——文档头说达成不代表每条路径都有证据。
   复验的第一动作永远是「找没有测试钉住的路径」。
2. **对照实验比断言更有说服力**：20 并发 1+19 的分布串行也能产出；
   串行对照实验里 message 的版本差才是重叠执行的铁证。写并发测试时先想"什么结果分布
   是串行也能给出的"。
3. **测试隔离是隐蔽炸弹**：固定 key + 残留数据 = 红/绿取决于跑测试的时机。
   任何依赖"库里恰好干净"的测试都要 autouse 清场。
4. **文档头可以是错的**：方案 §三说「reject 不动当前节点」，实现与业务语义都不认同——
   方案是历史记录，裁决写进实现注释与实现记录节，不改方案原文。

**B2 展望**：Redis Streams 接 Agent 任务队列；判断题预埋见 §五。

### 6.2 B3 前哨（2026-12-09，10 万行造数 + EXPLAIN 实战）

- **造数**（`scripts/seed_contracts.py`，commit `f177b95`）：10 万行 2.63s
  入库（executemany 38k 行/s），状态 20/30/40/8/2%、金额对数分布中位数
  98,787 元、跨 13 个月。坑：FK 1452 整批静默回滚（脚本误报成功，表里
  8 行）、自增空洞不能假设连续、金额 mu 差 100 倍单位（11.513→16.118）。
- **EXPLAIN 实战**（`scripts/explain_experiments.py`，迁移 0002）：

| 查询 | 加索引前 | 加索引后 | 关键索引 |
| --- | --- | --- | --- |
| Q2 ORDER BY created_at LIMIT 10 | type=ALL + filesort, rows=99532, 16.3ms | type=index + Backward scan, **rows=10, 0.6ms** | idx_contracts_created_at |
| Q3b 单客户时间线聚合 | type=ALL, rows=99532, 110ms | type=ref + **Using index**, rows=203, 0.7ms | idx_contracts_customer_created |
| Q1 LIKE '%合同%' | type=ALL, 0.6ms | type=ALL（不变） | —— B+树救不了前置通配 |

  - **最左前缀三实证**（idx_contracts_status_created）：status 单独走
    （ref, rows=1972, 0.7ms）/ created_at 单独——**MySQL 8.0 skip scan
    部分救了它**（rows=33174, 6.7ms，仍劣于严格最左）/ 组合走（range,
    3.4ms）。skip scan 是 8.0 优化器新特性，"b 单独不走"在 8.0 里要
    精确表述为"不走完整索引、但可能走跳跃扫描"。
  - **Q1 结论**：B+树按前缀有序组织，'%x%' 起点无处定位只能全扫；
    前缀索引只救右缀形态。全文索引/ES 是百万行才值得的运维增量——只写不实现。
  - **迁移 0002**：up/down/up 闭环；EXPLAIN 证据写进迁移 docstring。

### 6.3 隔离级别双 session 实验（B3 Day2，2026-12-10，招牌二）

`scripts/isolation_experiments.py`——两个**独立物理连接**（不是单连接多事务，
那没有"另一个事务"可言），四实验全过：

| 实验 | 现象 | 证明 |
| --- | --- | --- |
| 0 | session/global 均为 REPEATABLE-READ，四级别一句话 | 记录 |
| 1 RR 快照读 | A 开事务读 v0 → B 更新提交 → A 再读**仍 v0**；A commit 新开事务才见 v1 | 可重复读的成立条件 = 普通 SELECT 是快照读 |
| 2 当前读 | 同一事务里 A `FOR UPDATE` 再读 = **v1（B 已提交的新值）** | 快照读与当前读看到两个世界；乐观锁 version 校验必须当前读（B1 `_locked_contract` 的原理落点） |
| 3 间隙锁 | A 范围锁 amount IN (100,200) → B 插 150 **阻塞 2.0s** 直到 A commit 放行 | RR 防幻读的执行机制 = 锁"行之间的缝"，不只是行 |

**锁选型取舍节**（审批为什么乐观锁 / 何时必须悲观锁）：

- **乐观锁适合**：冲突率低（审批 20 并发只 1 冲突）、事务短（行锁几毫秒）、
  重试便宜（409 后刷新重提）。收益：用户思考时间不占 DB 连接。
- **悲观锁必须**：冲突率高（409 重试风暴比排队贵）、重试代价 > 等待代价、
  "检查与占用必须原子"（库存扣减/票据分配——检查是快照读时，
  检查通过到提交之间资源可能已被拿走，乐观锁结构上防不了）。
- **RR vs RC（今日必答）**：没有标准答案只有取舍。RC 锁少（无间隙锁）并发好、
  代价是不可重复读 + 语句级 binlog 风险；RR 快照稳定、间隙锁防幻读、
  代价是死锁面大。本项目用默认 RR：审批事务"读校验+写"同事务，
  快照一致性让校验语义直白，低频审批间隙锁代价可控。
  **面试话术：先问业务冲突率与一致性口径，再给取舍**——
  背"MySQL 默认 RR 所以 RR"是反面答案。

### 6.4 越权闭环（B3 Day4，2026-12-12，招牌四）

**所有权校验**：`contracts.created_by` 即 owner（JWT 通道建单时 `created_by=token.sub`），
service 五个写动作（submit/approve/reject/cancel/revise）统一经
`_locked_contract(owner=...)` 校验，非 owner → **403 FORBIDDEN**。
旧 API-Key 通道 `owner=None` 信任域内不校验（既有测试零回归）。
**带坏 Bearer → 401，绝不静默降级**——降级等于攻击者扔掉坏 token 就绕过校验。

**403 vs 404 的取舍**（清单必答）：

| 方案 | 优点 | 代价 |
| --- | --- | --- |
| 全 404（连自有资源也 404） | 探测面最小——攻击者分不清"不存在"与"无权" | 语义模糊，排障成本转嫁每个合法调用方 |
| **非自有 403 / 不存在 404（本项目）** | 语义分明，排障友好 | 响应差异可当存在性 oracle——但自增 id 本就可枚举，oracle 增量价值低 |

**越权矩阵（谁 × 对什么 × 预期）**：

| 谁 | 对什么 | 预期 | 证据 |
| --- | --- | --- | --- |
| Alice（JWT） | 自己的合同 × 5 个写动作 | 2xx | `test_owner_write_still_works` |
| Bob（JWT） | Alice 的合同 × 5 个写动作 | **403** ×5，且状态未被改动 | `test_non_owner_write_is_403` |
| Bob（JWT） | 不存在的合同 id | **404** CONTRACT_NOT_FOUND（先存在后权限） | `test_missing_contract_is_404_before_forbidden` |
| 旧 API-Key（无 Bearer） | 任何合同 | 2xx（owner=None） | `test_old_api_key_channel_unaffected` |
| 任何人 | 带坏 Bearer | **401**（不降级） | `test_bad_bearer_does_not_fall_through` |
| 任何人 | GET 合同详情 | 200（**读不设防**——演示系统取舍；生产按敏感度收紧） | — |

**SQL 注入复训**：owner（JWT sub）进 service 后全部走 SQLAlchemy 参数化
（%s 占位 / ORM where），无 f-string 拼接——越权防线与注入防线正交，
两层合起来才是安全闭环。

**本次踩的三个坑（全部留痕）**：

1. **PEP 563 延迟求值杀死嵌套依赖的 Header**（耗时最久）：依赖函数参数写
   `authorization: Annotated[str | None, Header()]`，在
   `from __future__ import annotations` 模块里被字符串化成 ForwardRef——
   FastAPI/Pydantic 组合下依赖**执行了但参数恒 None**（探针实锤 4 次 None），
   openapi 生成时才炸 PydanticUserError。修法：改直接形态
   `str | None = Header(default=None)`。
2. **TestClient 多实例 = 多循环**：每个请求新建 TestClient → 新 portal 循环 →
   上一循环的 aiomysql 连接悬空（`self._loop._proactor.send` → NoneType.send）。
   修法一：模块级共享单 client。修法二（治本）：conftest 设
   `BIZ_DB_POOL_NULLPOOL=1`——测试进程引擎用 NullPool，无跨循环状态
   （Day-1「引擎随事件循环生灭」教训的池化层落地）。
3. **清场 SQL 三连坑**：1093（DELETE 目标表不能在自己子查询里）、
   1451（父行被子行引用不能直接删）、孤儿行（前次失败残留）——
   最终用 MySQL 多表 DELETE + JOIN 形态。

**实现顺序上的诚实记录**：清单要求"红测试先行"，实际执行是**红测试与实现
交错推进**（矩阵测试写完即红，实现 owner 校验后变绿，但 Fix FakeService
签名与清场 SQL 用了 3 轮）——TDD 的"红"在安全功能上确实先暴露了
"完全没有所有权校验"这个事实本身。

### 6.5 慢查询日志 + 三基线对比（B3 收官，2026-12-13）

**慢查询日志（"上线后怎么发现慢 SQL"的答案）**：

```sql
SET GLOBAL long_query_time = 0.2;              -- biz 用户无 SUPER，root 在容器内设
SET GLOBAL log_queries_not_using_indexes = ON; -- 抓"形态不匹配"的全扫描
SET GLOBAL slow_query_log = ON;
```

压一轮 A3（7405 请求）+ EXPLAIN 实验全阶段：**零条 >0.2s 的真慢查询**——
热点路径全走索引（EXPLAIN 实验的预测被生产侧证据确认）。日志抓到的是
`not_using_indexes` 记录的全扫描形态（Q1 LIKE '%x%'、Q3 全表聚合，
Query_time 均 <0.2ms 但未用索引）——**慢日志的两层价值分别命中**：
真慢的（超阈值）与危险的（不用索引但暂时不慢，数据涨了会变成前一类）。

**JWT 开销实测**：`decode_token` 2000 次平均 **0.041ms/次**（HS256 验签）。
预期"P95 变化 <5%"**成立**：B3 vs B2 双实例 P95 61→62ms（+1.6%）、
P99 68ms 持平、稳态 QPS 54→51.4（-4.8%）——JWT 只在登录用 bcrypt
（~250ms，签发侧一次），接口验签微秒级，10 万行数据量对索引化的
热点查询无感。**预测 vs 实测一致**。

**演示环境配置与卡壳记录**（2026-12-16，排练 3 遍后定稿）：

- **演示专用启动命令**（8327，避开 DSH 网关的 8326——端口教训）：
  `$env:PLATFORM_KEY_QPS='30'; $env:PLATFORM_GLOBAL_QPS='100';
  uvicorn app.main:app --port 8327`——默认配额（3QPS×2s=6）会掐死
  7 步连续动线（实测卡壳：第 6 步 director approve 被 429，前 5 步
  请求 + 健康检查已耗尽容量）。
- **卡壳点 = 追问点对照**：
  1. 409 双击后 Retry-After 头缺失（VERSION_CONFLICT 不在限流路径，
     无退避语义——追问点：两种 409 的 header 差异）；
  2. 审计 3 条而非 4 条（**409 不留痕**——被拒的请求不是状态迁移，
     审计只记发生的迁移；追问点：为什么不记失败尝试）；
  3. 演示动线自身触发限流（防御机制挡住了演示者——追问点：
     演示环境与生产环境的配额该不该不同）。
- 复现：`python -X utf8 scripts/rehearse_demo.py`（7 步自检脚本，
  每步 PASS/FAIL + 卡壳点汇总——排练不是走流程，是可执行的剧本）。

**三条"面试一句话"草稿**（各带数字，出处都在本文档）：

1. **索引**：「10 万行上 EXPLAIN 实测——ORDER BY 加索引后 filesort
   全扫 16.3ms 变索引倒扫 0.6ms（rows 99532→10），单客户聚合用覆盖
   索引 110ms→0.7ms；LIKE '%x%' 谁也救不了，因为 B+树按前缀有序。」
2. **隔离级别**：「双 session 实证 RR 快照读与 FOR UPDATE 当前读
   看到两个世界——所以乐观锁的 version 校验必须当前读；间隙锁实测
   阻塞跨事务插入 2 秒直到对方提交。」
3. **JWT**：「双实例压测下 JWT 验签实测 0.041ms/次（P95 变化 <5%），
   代价是签发后无法撤销——所以 access 压到 30 分钟、refresh 只能
   换发不打业务接口；黑名单是规模后方案。」

（录音：对着上面三条各念 30 秒即成稿；60 秒长版见 docs/q9-redis-lock-answer.md。）

### 6.6 B3 Gate 复跑 + 周复盘（2026-12-14）

**Gate 7 项全过**（2026-12-14 活体）：五容器 healthy、迁移 0003 (head)、
10 万行重灌后分布逐项复现（seed=42 确定性——**造数可复现是分布自检
的前提**）、1507 全绿、双实例三连 ✅✅✅、双进程限流 30/40、慢日志活体 332 行。

**B3 周复盘——最大的坑（按代价排序）**：

1. **PEP 563 延迟求值 vs FastAPI 嵌套依赖**（约 1.5h）：`Annotated[
   str|None, Header()]` 在 future-annotations 模块里被字符串化，
   依赖执行但参数恒 None，且唯一显性报错藏在 openapi 生成的
   PydanticUserError 里。教训：**嵌套依赖（Depends 包 Header）用直接
   形态注解**；"参数恒为默认值"先怀疑注解被延迟求值，再怀疑头没发。
2. **池化连接 × 多循环**（约 1h）：进程级引擎单例 + TestClient 每测试
   新 portal 循环 = 第二个测试 checkout 旧循环连接当场崩。教训：
   **连接的"宿主循环"是资源身份的一部分**；测试进程用 NullPool，
   生产保留池。
3. **静默失败三连**（造数 FK 1452 整批回滚误报成功 / LOAD DATA
   local_infile=OFF 静默 / 清场 SQL 1093）：共同根因是**把失败当成
   可吞的分支**。教训：批量写入的失败必须上抛 + 行数复核，
   "completed"后面必须跟 COUNT 验证。

**B4 预习（只读）**：

- **台账格式**：沿用本文档的四档处理（保留/改保守/删/补测）+ 复现
  命令列——B4 的每个数字照此入库。
- **简历融合清单**（B4 完成后对照）：技能栏是否需要新条目 / 项目三条目
  每条是否带实测数字 / 数字是否都能在台账找到出处 / 有无"未验证"标注
  被漏写。
- B4 主题待题库下发后定方向（EXPLAIN 深水区已铺好 10 万行实验田）。

### 6.1 B2 周复盘（2026-12-03 收官）

**数字**：基线 1445 → B1 收官 1489（含 B1 的 +44）→ B2 收官 **1489**（B2 净增
44 条测试：缓存 10 + 限流 7 + 锁 5 + 领取锁 4 + B1 补齐 18）；commit 链：
`c862194`→`878fc64`→`64a16c9`→`9d2d5d6`→`2acac74`→`c1139dd`→`96af0b1`
→`18cdb7a`→`52cb00b`→`1d18de4`→`11a19a9`→`f0db3a4`→`84d80b0`。

**本周最大的坑**（按浪费时长排序）：

1. **镜像与代码库脱节**（浪费 ~40 分钟）：双实例第一次部署用 W12 的 v1.3
   镜像，容器里根本没有 `app/biz/`——验证三连"失败"了两轮才发现不是代码
   错是镜像旧。教训：**脚本语言的部署产物没有编译期检查**，部署前
   `docker exec <容器> ls /app/app/biz` 或构建时打版本号。
2. **PowerShell 管道写文件的编码坑**（两次中招）：`Get-Content | Set-Content
   -Encoding utf8` 中文截断坏字节 + YAML 换行被吞。教训：多行替换用
   write 工具全量重写，不走 shell 管道。
3. **验证实验探测服务端配置**（逻辑错一轮）：拿宿主机默认配额（6）等容器
   429（配额 1000）。教训：**验证"共享"这类命题直接读共享存储的实况
   （Redis 计数键），不要间接探测服务端行为**。
4. **共享状态打爆自己的测试**：Redis 计数跨测试存活，conftest 不清则
   v2 契约测试 6 条红。教训：分布式键进测试隔离清单（`b2:test:` 前缀 +
   autouse 清理）。

**可迁移方法**（B1 复盘四条的 B2 版）：

- **失败实验先行**：本地桶超发、锁误删事故、TTL=-1 永生——每个特性
  先写"错误版复现"，正确版的价值才有对照物；
- **证据优先于探测**：证明"共享"读共享存储计数，不数服务端的 429；
- **对照实验控制预热状态**：两轮压测的缓存状态不同，5ms vs 49ms 是
  缓存不对称不是"双实例更快"——差异归因前先核对两侧是否同态。

**B3 预习（只读目录，B2 题库后开工）**：

1. **EXPLAIN**：`EXPLAIN` / `EXPLAIN ANALYZE` 的 type/ref/rows/Extra 四列
   怎么读；全表扫描 vs 索引扫描的判断；B1 的 `idx_contracts_status_created`
   正好当活体（报表 SQL 是否走联合索引）。
2. **隔离级别**：RU/RC/RR/Serializable 四级与各自的现象（脏读/不可重复读/
   幻读）；MySQL 默认 RR + MVCC 快照读的语义；B1 并发测试的
   REPEATABLE-READ 配置正好当活体（为什么乐观锁语义在 RR 下验证）。
3. **JWT**：三段结构（header.payload.signature）、无状态鉴权 vs API Key
   有状态表的取舍、过期与刷新、签名算法不匹配攻击——对照本项目的
   `X-API-Key`（B1 的鉴权是"共享秘密"模型，JWT 是"签名自证"模型，
   各自的失效与吊销语义是面试区分点）。
