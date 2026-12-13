r"""Streamlit 多页入口：问答 UI / 合同审批页二选一。

运行（审批页需要 MySQL 容器 + NullPool——跨重跑循环绑定问题见 db.py）：
    $env:BIZ_DB_POOL_NULLPOOL="1"
    $env:BIZ_DB_URL="mysql+aiomysql://biz:biz_dev@127.0.0.1:3307/biz_contracts"
    .venv\Scripts\streamlit run app/ui/run_ui.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 审批页会跨重跑复用连接池——Streamlit 每次交互新循环，
# NullPool 是"跨循环连接"的唯一安全形态（Day-4 实测教训）。
os.environ.setdefault("BIZ_DB_POOL_NULLPOOL", "1")
os.environ.setdefault("BIZ_DB_URL", "mysql+aiomysql://biz:biz_dev@127.0.0.1:3307/biz_contracts")

import streamlit as st  # noqa: E402

page = st.sidebar.radio("页面", ["💬 知识库问答", "📋 合同审批"], index=1)

if page == "📋 合同审批":
    from app.ui.approval_page import render

    render()
else:
    from app.ui.streamlit_app import main

    main()
