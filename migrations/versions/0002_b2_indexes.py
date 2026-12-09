"""B2/B3 新增索引的迁移（0002）：EXPLAIN 实战的落地物。

三个索引各自的 EXPLAIN 证据（scripts/explain_experiments.py，10 万行实测）：

- idx_contracts_created_at：
    Q2 ORDER BY created_at DESC LIMIT 10 在加索引前
    type=ALL + Using filesort（rows=99532, 16.3ms）；
    加后 type=index + Backward index scan（rows=10, 0.6ms）——
    排序从"全扫+排序"变成"沿索引倒着走 10 步"。
- idx_contracts_customer_created (customer_id, created_at)：
    单客户时间线聚合（Q3b）type=ALL → type=ref，rows 99532→203，
    110ms → 0.7ms，Extra 出现 Using index（覆盖索引，回表都省了）。
    全表聚合（Q3 原形）仍 type=ALL——大范围聚合优化器判全扫便宜，
    不是索引失效，是查询形态与索引的匹配问题。
- idx_contracts_title_prefix (title(20))：
    为 LIKE '合同%' 右缀形态准备的；'%合同%' 前置通配救不了
    （B+树按前缀有序，起点无处定位）——留作形态对照，EXPLAIN 不变。

downgrade 倒序删（MySQL 1553 教训：FK 支撑索引先删外键——
本迁移三个索引都不被 FK 依赖，直接删安全）。
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None


def upgrade() -> None:
    op.create_index("idx_contracts_title_prefix", "contracts", [sa.text("title(20)")])
    op.create_index("idx_contracts_created_at", "contracts", ["created_at"])
    op.create_index("idx_contracts_customer_created", "contracts", ["customer_id", "created_at"])


def downgrade() -> None:
    op.drop_index("idx_contracts_customer_created", table_name="contracts")
    op.drop_index("idx_contracts_created_at", table_name="contracts")
    op.drop_index("idx_contracts_title_prefix", table_name="contracts")
