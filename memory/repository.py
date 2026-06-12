"""会话 + 消息 + 反馈 异步 CRUD"""

from datetime import datetime, timezone
from typing import Sequence

from sqlalchemy import select, update, delete, func
from sqlalchemy.ext.asyncio import AsyncSession

from memory.models import Session, Message, Feedback


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ── Session ────────────────────────────────────────────────

async def create_session(
    db: AsyncSession,
    session_id: str,
    title: str = "新对话",
) -> Session:
    s = Session(session_id=session_id, title=title)
    db.add(s)
    await db.commit()
    await db.refresh(s)
    return s


async def get_session(db: AsyncSession, session_id: str) -> Session | None:
    return await db.get(Session, session_id)


async def list_sessions(
    db: AsyncSession,
    limit: int = 20,
    offset: int = 0,
    active_only: bool = True,
) -> Sequence[Session]:
    stmt = select(Session).order_by(Session.updated_at.desc())
    if active_only:
        stmt = stmt.where(Session.is_active == True)
    stmt = stmt.limit(limit).offset(offset)
    result = await db.execute(stmt)
    return result.scalars().all()


async def update_session_title(db: AsyncSession, session_id: str, title: str):
    await db.execute(
        update(Session).where(Session.session_id == session_id).values(title=title)
    )
    await db.commit()


async def deactivate_session(db: AsyncSession, session_id: str):
    await db.execute(
        update(Session)
        .where(Session.session_id == session_id)
        .values(is_active=False, updated_at=_now())
    )
    await db.commit()


async def delete_session(db: AsyncSession, session_id: str):
    await db.execute(delete(Session).where(Session.session_id == session_id))
    await db.commit()


async def increment_message_count(db: AsyncSession, session_id: str):
    await db.execute(
        update(Session)
        .where(Session.session_id == session_id)
        .values(
            message_count=Session.message_count + 1,
            updated_at=_now(),
        )
    )
    await db.commit()


# ── Message ────────────────────────────────────────────────

async def add_message(
    db: AsyncSession,
    session_id: str,
    role: str,
    content: str,
    intent_type: str | None = None,
    metadata: dict | None = None,
) -> Message:
    msg = Message(
        session_id=session_id,
        role=role,
        content=content,
        intent_type=intent_type,
        metadata_=metadata or {},
    )
    db.add(msg)
    await db.commit()
    await db.refresh(msg)
    return msg


async def get_session_messages(
    db: AsyncSession,
    session_id: str,
    limit: int = 50,
) -> Sequence[Message]:
    stmt = (
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(Message.created_at.asc())
        .limit(limit)
    )
    result = await db.execute(stmt)
    return result.scalars().all()


# ── Feedback ───────────────────────────────────────────────

async def add_feedback(
    db: AsyncSession,
    message_id: int,
    rating: int,
    comment: str = "",
) -> Feedback:
    fb = Feedback(message_id=message_id, rating=rating, comment=comment)
    db.add(fb)
    await db.commit()
    await db.refresh(fb)
    return fb
