"""0003: users 表（B3 Day3 JWT 认证的载体）。

为什么 username/password_hash/role 三列就够：本模块认证走 JWT 无状态
（无 session 表、无 revoke 表——取舍见 app/biz/auth.py docstring），
role 是未来按角色限权的锚点，现在只有 'admin'/'user' 两值。

password_hash 用 bcrypt（cost 可配，默认 12）：bcrypt 自带盐、
慢哈希防暴力，密码永不落明文。
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.mysql import VARCHAR

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: tuple[str, ...] | None = None
depends_on: tuple[str, ...] | None = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column(
            "id", sa.dialects.mysql.BIGINT(unsigned=True), autoincrement=True, nullable=False
        ),
        sa.Column("username", VARCHAR(64), nullable=False),
        sa.Column("password_hash", VARCHAR(128), nullable=False),
        sa.Column("role", VARCHAR(16), nullable=False, server_default="user"),
        sa.Column("created_at", sa.DateTime(3), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("username", name="uk_users_username"),
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
    )


def downgrade() -> None:
    op.drop_table("users")
