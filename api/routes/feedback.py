"""反馈接口"""

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from memory.database import get_session as get_db_session
from memory.repository import add_feedback

router = APIRouter(prefix="/api/feedback", tags=["feedback"])


class FeedbackRequest(BaseModel):
    message_id: int = Field(..., description="消息 ID")
    rating: int = Field(..., ge=1, le=5, description="评分 1-5")
    comment: str = Field(default="", description="反馈备注")


@router.post("", status_code=201)
async def submit_feedback(req: FeedbackRequest, db: AsyncSession = Depends(get_db_session)):
    """提交消息反馈"""
    try:
        feedback = await add_feedback(db, req.message_id, req.rating, req.comment)
        return {"status": "ok", "id": feedback.id}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"提交失败: {e}")
