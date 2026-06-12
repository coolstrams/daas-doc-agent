"""会话管理接口"""

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from memory.database import get_session as get_db_session
from memory.repository import (
    create_session,
    get_session,
    list_sessions,
    get_session_messages,
    delete_session,
    update_session_title,
)

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


class CreateSessionRequest(BaseModel):
    title: str = Field(default="新对话", max_length=256)


class UpdateSessionRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=256)


class SessionInfo(BaseModel):
    session_id: str
    title: str
    message_count: int
    created_at: str
    updated_at: str


class MessageInfo(BaseModel):
    id: int
    role: str
    content: str
    intent_type: str | None
    created_at: str


# ── CRUD ───────────────────────────────────────────────────

@router.post("", response_model=SessionInfo, status_code=201)
async def create(req: CreateSessionRequest, db: AsyncSession = Depends(get_db_session)):
    """创建新会话"""
    import uuid
    sid = uuid.uuid4().hex[:16]
    session = await create_session(db, sid, title=req.title)
    return _session_to_info(session)


@router.get("", response_model=list[SessionInfo])
async def list_all(
    limit: int = 20,
    offset: int = 0,
    db: AsyncSession = Depends(get_db_session),
):
    """获取会话列表"""
    limit = max(1, min(limit, 200))
    sessions = await list_sessions(db, limit=limit, offset=offset)
    return [_session_to_info(s) for s in sessions]


@router.get("/{session_id}", response_model=SessionInfo)
async def get_one(session_id: str, db: AsyncSession = Depends(get_db_session)):
    """获取会话详情"""
    session = await get_session(db, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return _session_to_info(session)


@router.put("/{session_id}")
async def update(session_id: str, req: UpdateSessionRequest, db: AsyncSession = Depends(get_db_session)):
    """更新会话标题"""
    session = await get_session(db, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    await update_session_title(db, session_id, req.title)
    return {"status": "ok"}


@router.delete("/{session_id}")
async def remove(session_id: str, db: AsyncSession = Depends(get_db_session)):
    """删除会话"""
    session = await get_session(db, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    await delete_session(db, session_id)
    return {"status": "deleted", "session_id": session_id}


@router.get("/{session_id}/messages", response_model=list[MessageInfo])
async def list_messages(
    session_id: str,
    limit: int = 50,
    db: AsyncSession = Depends(get_db_session),
):
    """获取会话消息历史"""
    limit = max(1, min(limit, 200))
    session = await get_session(db, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    messages = await get_session_messages(db, session_id, limit=limit)
    return [_message_to_info(m) for m in messages]


# ── Helpers ────────────────────────────────────────────────

def _session_to_info(s) -> SessionInfo:
    return SessionInfo(
        session_id=s.session_id,
        title=s.title or "新对话",
        message_count=s.message_count or 0,
        created_at=s.created_at.isoformat() if s.created_at else "",
        updated_at=s.updated_at.isoformat() if s.updated_at else "",
    )


def _message_to_info(m) -> MessageInfo:
    return MessageInfo(
        id=m.id,
        role=m.role,
        content=m.content[:500] if m.content else "",  # 列表截断
        intent_type=m.intent_type,
        created_at=m.created_at.isoformat() if m.created_at else "",
    )
