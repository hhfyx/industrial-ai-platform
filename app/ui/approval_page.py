"""合同审批页（B3 收尾：Streamlit tab）——连接 B1-B3 全部后端能力。

## 为什么单独一个文件而不是塞进 streamlit_app.py

问答 UI 有 833 行且自成一体（模型/索引/会话三大块）；审批页的状态
（当前合同、表单、token）与之零交集。分开 = 两边互不搅动，也让
"问答页面改版"和"审批页面改版"可以独立提交。

## 与后端的连接方式

直接调 `ContractService` + `ContractRepository`（进程内调用，不走 HTTP）
——Streamlit 与 API 同进程部署时省一层网络；同时本页的每个按钮都把
乐观锁/409/403 的**原始错误体**翻译成人话，这是"把防御机制变成可演示
剧本"的实现层。

## 今日必答（409 加分项）的界面落点

approve/reject 按钮旁边有 expected_version 输入框（默认填当前 version），
演示剧本：两个浏览器窗口同时 approve → 先到的 200，后到的收到
409 VERSION_CONFLICT → 页面把错误体里的 message（"该合同已被他人处理，
当前 version=2，你提交的是 1"）原样展示——乐观锁从注释变成看得见的交互。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.biz.schemas import (  # noqa: E402
    ApprovalAction,
    ContractCreate,
    CustomerCreate,
    ReviseAction,
)
from app.biz.service import ContractService  # noqa: E402
from app.core.errors import AppError  # noqa: E402

PAGE_TITLE = "合同审批 · industrial-ai-platform"

# 演示用身份：不做登录页（JWT 全链路在 API 层已测），这里用输入框模拟
# "谁在操作"——owner 校验的 403 直接可见。


def _service() -> ContractService:
    """service 单例（连接池跨重跑复用，与 db.py 的装配纪律一致）。"""
    if "biz_service" not in st.session_state:
        from app.biz.db import get_sessionmaker

        st.session_state.biz_service = ContractService(sessionmaker=get_sessionmaker())
    return st.session_state.biz_service


def _run_async(coro) -> Any:  # noqa: ANN001
    """Streamlit 脚本是同步的；每次交互用一个新循环跑 async 调用。

    注意：连接池的循环绑定问题在这里被 NullPool 规避——
    `BIZ_DB_POOL_NULLPOOL=1` 时引擎无池化连接（见 db.py），跨循环安全。
    本页启动时（streamlit run）由 run_ui.py 设置该变量。
    """
    import asyncio

    return asyncio.run(coro)


def _friendly_error(exc: Exception) -> str:
    """把后端错误体翻译成演示友好文案（409 是主角，403/404/超时各有其词）。"""
    if isinstance(exc, AppError):
        code = exc.code
        if code == "VERSION_CONFLICT":
            return (
                f"⚔️ **乐观锁生效（409 VERSION_CONFLICT）**\n\n{exc.message}\n\n"
                "这正是演示点：另一个审批人先提交了，本页拿到的 version 已过期——"
                "数据库拒绝覆盖别人的决策。刷新后带着新 version 重试即可。"
            )
        if code == "INVALID_STATE_TRANSITION":
            return f"🔒 **状态机拒绝（409）**\n\n{exc.message}——当前状态不允许这个动作。"
        if code == "FORBIDDEN":
            return f"🚫 **越权拦截（403）**\n\n{exc.message}——你不是这张合同的 owner。"
        if code == "CONTRACT_NOT_FOUND" or code == "CUSTOMER_NOT_FOUND":
            return f"🔍 **不存在（404）**\n\n{exc.message}"
        if code == "DUPLICATE_CONTRACT_NO":
            return f"📋 **单号重复（409）**\n\n{exc.message}"
        return f"⚠️ {code}: {exc.message}"
    return f"❌ 调用失败：{type(exc).__name__}: {exc}"


def _current_actor() -> str:
    """当前操作人：侧栏输入 username（演示用）；越权演示时换一个名字即可。"""
    return st.session_state.get("actor", "demo-user")


def render() -> None:
    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    st.title("📋 合同审批")
    st.caption("乐观锁 / 状态机 / 审计日志 / 所有权校验 —— 全部来自活体后端（MySQL 容器须在跑）")

    svc = _service()
    actor = _current_actor()

    # ---------------------------------------------------------------- 侧栏：身份 + 演示剧本
    with st.sidebar:
        st.subheader("操作人")
        st.session_state.actor = st.text_input(
            "username（owner）", value=st.session_state.get("actor", "demo-user")
        )
        st.caption("越权演示：换一个 username 再点别人的合同按钮 → 403")

        st.divider()
        st.subheader("🎬 演示剧本：409 乐观锁")
        st.markdown(
            "1. 开两个浏览器窗口（或普通+无痕）都停在本页\n"
            "2. 两边都加载同一张 pending 合同\n"
            "3. 窗口 A 点「 approve」→ 200\n"
            "4. 窗口 B 点「approve」（version 还是旧的）→ **409 冲突页**\n"
            "5. 面试官看到的就是「version 乐观锁防止了两审批人互相覆盖」"
        )

    # ---------------------------------------------------------------- 建客户/合同表单
    col_form, col_list = st.columns([1, 1])
    with col_form:
        st.subheader("① 新建客户与合同")
        with st.form("create-form", border=True):
            cust_name = st.text_input(
                "客户名", value=f"演示客户-{st.session_state.get('nonce', '')}"
            )
            contract_no = st.text_input(
                "合同号", value=f"HT-UI-{st.session_state.get('nonce', '')}"
            )
            title = st.text_input("标题", "演示合同")
            amount_yuan = st.number_input(
                "金额（元）", min_value=1.0, value=50_000.0, step=10_000.0
            )
            submitted = st.form_submit_button("创建（draft + 审批节点）")
        if submitted:
            try:
                cust, _ = _run_async(svc.create_customer(CustomerCreate(name=cust_name)))
                contract, _ = _run_async(
                    svc.create_contract(
                        ContractCreate(
                            contract_no=contract_no,
                            customer_id=cust["id"],
                            title=title,
                            amount_cents=int(amount_yuan * 100),
                        ),
                        created_by=actor,
                    )
                )
                st.session_state["nonce"] = str(st.session_state.get("nonce", "")) + "x"
                st.success(
                    f"✅ 客户 #{cust['id']} + 合同 #{contract['id']}（draft），"
                    f"节点数 {len(contract['nodes'])}（金额路由）"
                )
            except AppError as exc:
                st.error(_friendly_error(exc))
            except Exception as exc:  # noqa: BLE001
                st.error(_friendly_error(exc))

    with col_list:
        st.subheader("② 合同列表（按状态过滤）")
        status_filter = st.selectbox(
            "状态",
            ["全部", "draft", "pending", "approved", "rejected", "cancelled"],
        )
        try:
            from app.biz.repository import ContractRepository

            rows, total = _run_async(
                ContractRepository().list_contracts(
                    status=None if status_filter == "全部" else status_filter, page=1, size=10
                )
            )
            st.caption(f"共 {total} 张（显示前 10）")
        except Exception as exc:  # noqa: BLE001
            rows, total = [], 0
            st.error(_friendly_error(exc))

        if not rows:
            st.info("没有符合条件的合同——用左边表单建一张。")
        else:
            for row in rows:
                nodes_summary = " / ".join(
                    f"{n['role']}:{n['status']}" for n in row.get("nodes", [])
                )
                if st.button(
                    f"#{row['id']} {row['contract_no']} [{row['status']}] v{row['version']} "
                    f"¥{row['amount_yuan']:,.0f} · {nodes_summary}",
                    key=f"pick-{row['id']}",
                ):
                    st.session_state["selected_id"] = row["id"]
                    st.session_state["selected_version"] = row["version"]
                    st.rerun()

    # ---------------------------------------------------------------- 审批操作台
    selected = st.session_state.get("selected_id")
    if not selected:
        st.divider()
        st.info("从上面列表点一张合同进入审批操作台。")
        return

    st.divider()
    st.subheader(f"③ 审批操作台 — 合同 #{selected}")

    try:
        detail = _run_async(ContractRepository().get_detail(selected))
    except AppError as exc:
        st.error(_friendly_error(exc))
        return
    except Exception as exc:  # noqa: BLE001
        st.error(_friendly_error(exc))
        return

    info_col, node_col = st.columns([1, 1])
    with info_col:
        st.markdown(
            f"**状态** `{detail['status']}` · **version** `{detail['version']}` · "
            f"**金额** ¥{detail['amount_yuan']:,.0f} · **owner** `{detail['created_by']}`"
        )
        if detail["created_by"] != actor:
            st.warning(
                f"⚠️ 你是 `{actor}`，这张合同的 owner 是 `{detail['created_by']}`——"
                f"写操作会被 403 拦截（越权演示）。"
            )
    with node_col:
        st.markdown("**审批链**")
        for n in detail["nodes"]:
            st.markdown(
                f"- seq {n['seq']} `{n['role']}` → **{n['status']}**"
                + (f"（{n['approver']}）" if n["approver"] else "")
            )

    # ---------------------------------------------------------------- 动作按钮 + expected_version
    st.markdown("**动作**（expected_version 输入框 = 乐观锁的客户端一半）")
    ver = st.number_input("expected_version", min_value=0, value=int(detail["version"]), step=1)
    comment = st.text_input("备注", "演示备注")
    action_col = st.columns(5)
    clicked: str | None = None
    if action_col[0].button("✅ approve"):
        clicked = "approve"
    if action_col[1].button("❌ reject"):
        clicked = "reject"
    if action_col[2].button("🚫 cancel"):
        clicked = "cancel"
    if action_col[3].button("✏️ revise"):
        clicked = "revise"
    if action_col[4].button("submit"):
        clicked = "submit"

    if clicked:
        try:
            if clicked == "submit":
                result = _run_async(svc.submit(selected, actor=actor, owner=actor))
            elif clicked == "revise":
                result = _run_async(svc.revise(selected, ReviseAction(actor=actor), owner=actor))
            else:
                action = ApprovalAction(
                    comment=comment or None,
                    expected_version=int(ver),
                    actor=actor,
                )
                result = _run_async(getattr(svc, clicked)(selected, action, owner=actor))
            st.success(
                f"✅ {clicked} 成功 → status=`{result['status']}` version=`{result['version']}`"
            )
            st.session_state["selected_version"] = result["version"]
        except AppError as exc:
            st.error(_friendly_error(exc))
        except Exception as exc:  # noqa: BLE001
            st.error(_friendly_error(exc))
        st.rerun()

    # ---------------------------------------------------------------- 审计日志时间线
    st.divider()
    st.subheader("④ 审计日志时间线")
    logs = detail.get("logs", [])
    if not logs:
        st.caption("还没有日志（draft 合同未 submit）")
    for log in logs:
        icon = {"submit": "📤", "approve": "✅", "reject": "❌", "cancel": "🚫", "revise": "✏️"}.get(
            log["action"], "•"
        )
        st.markdown(
            f"{icon} `{log['created_at']}` **{log['actor']}** {log['action']}："
            f"`{log['from_status']}` → `{log['to_status']}`"
            + (f"（{log['comment']}）" if log["comment"] else "")
        )
