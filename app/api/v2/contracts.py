"""合同审批的 5 类端点（docs/module-contract-approval.md §四）。

契约沿用项目既有约定：

- `X-API-Key` 鉴权与双层限流：v2 的 `require_api_key` 依赖，一行声明；
- 错误一律 `AppError` → 统一 4 字段错误体 `{code, message, request_id, details}`；
- `Idempotency-Key` 请求头可选：命中历史键时响应头带
  `X-Idempotent-Replay: true`，调用方能区分"新执行"和"重放"。

路由层不做业务判断：所有状态/版本/幂等逻辑在 ContractService，
这里只做 HTTP 形状（状态码、响应模型、头）。service 通过 `Depends`
注入（ServiceDep）—— 测试用 dependency_overrides 换假实现，
这正是依赖注入存在的理由之一（conftest.py 同款机制）。
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import JSONResponse

from app.biz import auth
from app.biz.schemas import (
    ApprovalAction,
    ContractCreate,
    ContractDetailOut,
    ContractOut,
    CustomerCreate,
    CustomerOut,
    ReviseAction,
)
from app.biz.service import ContractService
from app.core.deps import RequestIdDep
from app.core.errors import AppError
from app.core.security import require_api_key

router = APIRouter(
    prefix="/api/v2",
    tags=["contracts"],
    dependencies=[Depends(require_api_key)],
)


def get_jwt_owner(
    authorization: str | None = Header(default=None),
) -> str | None:
    """从 Bearer token 解出 owner（JWT sub）。

    ⚠ 这个函数的参数注解**不能用 `Annotated[str | None, Header()]` 形态**：
    本模块顶部有 `from __future__ import annotations`（PEP 563 延迟求值），
    Annotated 里的注解被字符串化成 ForwardRef，嵌套依赖（Depends 里包
    Header）的解析在 FastAPI/Pydantic 组合下拿不到真实类型——实测现象是
    依赖被执行但 authorization 恒为 None（探针实锤），openapi 生成时
    PydanticUserError: 'is not fully defined'。
    用 `str | None = Header(default=None)` 直接形态绕开延迟求值。

    三种结果：
    - 有效 access token → username（写路径按它做所有权校验，403 依据）；
    - 无 Authorization 头 → None（旧 API-Key 通道，信任域内不校验）；
    - 带头但 token 坏 → 401（与 /auth/me 同形状——带了就验，验不过拒绝，
      绝不静默降级成 API-Key 通道：降级 = 攻击者扔掉坏 token 就绕过校验）。
    """
    if not authorization:
        return None
    if not authorization.startswith("Bearer "):
        raise AppError(
            code="UNAUTHORIZED",
            message="Authorization 必须是 Bearer 形态",
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = authorization.removeprefix("Bearer ").strip()
    try:
        payload = auth.decode_token(token, expected_type="access")
    except auth.TokenError as exc:
        raise AppError(
            code="UNAUTHORIZED",
            message=str(exc),
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    return payload["sub"]


OwnerDep = Annotated[str | None, Depends(get_jwt_owner)]


def get_contract_service() -> ContractService:
    """service 装配（惰性）。

    为什么不在 import 时构造：service 构造会触碰 db.get_sessionmaker()
    → get_engine()，后者要求 BIZ_DB_URL 已设置。import app.main 时
    （conftest 收集离线测试）绝不能因缺数据库配置而炸 —— 装配推迟到
    第一个请求，配置错误挡在启动时而不是 import 时。
    与 app.core.deps.get_extractor 同一条纪律。
    """
    return ContractService()


def get_contract_service_dep() -> ContractService:
    """FastAPI 依赖入口。单层包装让 dependency_overrides 有稳定的覆盖键。"""
    return get_contract_service()


ServiceDep = Annotated[ContractService, Depends(get_contract_service_dep)]


def _idem_header(request: Request, replayed: bool) -> dict[str, str]:
    """命中幂等键时显式回一个头 —— 重放与新执行对调用方可区分（W8 纪律）。"""
    return {"X-Idempotent-Replay": "true"} if replayed else {}


@router.post("/customers", status_code=201, response_model=CustomerOut)
async def create_customer(
    payload: CustomerCreate, request: Request, request_id: RequestIdDep, service: ServiceDep
) -> CustomerOut:
    """建客户（§4.1）。重名 409 DUPLICATE_CUSTOMER。"""
    data, replayed = await service.create_customer(
        payload, idempotency_key=request.headers.get("Idempotency-Key")
    )
    return JSONResponse(status_code=201, content=data, headers=_idem_header(request, replayed))


@router.get("/_owner_probe")
async def owner_probe(
    authorization: Annotated[str | None, Header()] = None, owner: OwnerDep = None
) -> dict:
    """DEBUG：直接路由参数 vs 嵌套依赖的 Header 对比。"""
    print(f"[probe-direct] authorization = {authorization!r}")
    return {"direct": authorization}


@router.post("/contracts", status_code=201, response_model=ContractOut)
async def create_contract(
    payload: ContractCreate,
    request: Request,
    request_id: RequestIdDep,
    service: ServiceDep,
    owner: OwnerDep,
) -> ContractOut:
    """建合同（draft，预生成审批节点）。客户不存在 404，单号重复 409。"""
    data, replayed = await service.create_contract(
        payload, idempotency_key=request.headers.get("Idempotency-Key"), created_by=owner or "api"
    )
    return JSONResponse(status_code=201, content=data, headers=_idem_header(request, replayed))


@router.post("/contracts/{contract_id}/submit", response_model=ContractOut)
async def submit_contract(
    contract_id: int, request: Request, service: ServiceDep, owner: OwnerDep
) -> ContractOut:
    """draft → pending。提交人从请求体拿不到（无 body），用头或默认。"""
    actor = request.headers.get("X-Actor", "system")
    data = await service.submit(contract_id, actor, owner=owner)
    return JSONResponse(status_code=200, content=data)


@router.post("/contracts/{contract_id}/approve", response_model=ContractOut)
async def approve_contract(
    contract_id: int, payload: ApprovalAction, service: ServiceDep, owner: OwnerDep
) -> ContractOut:
    """通过当前节点。非末节点 → 仍 pending；末节点 → approved。版本冲突 409。"""
    data = await service.approve(contract_id, payload, owner=owner)
    return JSONResponse(status_code=200, content=data)


@router.post("/contracts/{contract_id}/reject", response_model=ContractOut)
async def reject_contract(
    contract_id: int, payload: ApprovalAction, service: ServiceDep, owner: OwnerDep
) -> ContractOut:
    """驳回：pending → rejected，余下节点 skipped。"""
    data = await service.reject(contract_id, payload, owner=owner)
    return JSONResponse(status_code=200, content=data)


@router.post("/contracts/{contract_id}/cancel", response_model=ContractOut)
async def cancel_contract(
    contract_id: int, payload: ApprovalAction, service: ServiceDep, owner: OwnerDep
) -> ContractOut:
    """撤回：draft|pending → cancelled。pending 已有人决策则 409。"""
    data = await service.cancel(contract_id, payload, owner=owner)
    return JSONResponse(status_code=200, content=data)


@router.post("/contracts/{contract_id}/revise", response_model=ContractOut)
async def revise_contract(
    contract_id: int, payload: ReviseAction, service: ServiceDep, owner: OwnerDep
) -> ContractOut:
    """重提：rejected → draft，审批链重置。"""
    data = await service.revise(contract_id, payload, owner=owner)
    return JSONResponse(status_code=200, content=data)


@router.get("/contracts", response_model=list[ContractOut])
async def list_contracts(
    status: str | None = None,
    customer_id: int | None = None,
    page: int = 1,
    size: int = 20,
) -> list[dict]:
    """分页列表（§4.3）。过滤非法 status → 422（在 repository 里抛）。"""
    from app.biz.repository import ContractRepository

    rows, _total = await ContractRepository().list_contracts(
        status=status, customer_id=customer_id, page=page, size=size
    )
    return rows


@router.get("/contracts/{contract_id}", response_model=ContractDetailOut)
async def get_contract(contract_id: int) -> dict:
    """详情：合同 + 节点 + 审计日志。"""
    from app.biz.repository import ContractRepository

    return await ContractRepository().get_detail(contract_id)


__all__ = ["ServiceDep", "get_contract_service", "get_contract_service_dep", "router"]
