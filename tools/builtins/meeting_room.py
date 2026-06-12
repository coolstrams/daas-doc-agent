"""会议室预订工具 — 预订/查询会议室

Mock: 返回模拟预订结果
生产: 替换 _book_room_impl 为 OA / 企业日历 / Exchange API
"""

import logging

from tools.base import ToolDefinition
from tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


# ── 实现层 ─────────────────────────────────────────────────

async def _book_room_impl(
    room: str,
    date: str,
    start_time: str,
    end_time: str,
    topic: str,
    attendees: str = "",
) -> dict:
    """Mock — 返回模拟预订结果"""
    logger.info(
        f"[MOCK] 预订会议室: room={room}, date={date}, "
        f"time={start_time}-{end_time}, topic={topic}"
    )

    return {
        "room": room,
        "date": date,
        "start_time": start_time,
        "end_time": end_time,
        "topic": topic,
        "attendees": attendees,
        "booking_id": f"BK-{date}-{start_time.replace(':', '')}",
        "status": "已预订",
        "message": (
            f"已成功预订 {date} {start_time}-{end_time} 的 {room}\n"
            f"会议主题: {topic}\n"
            + (f"参会人: {attendees}" if attendees else "")
        ),
        "mock": True,
    }


# ── 工具注册 ──────────────────────────────────────────────

def register_meeting_room_tool():
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="book_meeting_room",
            description="预订会议室，需要提供会议室名称、日期、时间段和会议主题",
            parameters_schema={
                "type": "object",
                "properties": {
                    "room": {
                        "type": "string",
                        "description": "会议室名称，如 3号会议室 / A201 / 大会议室",
                    },
                    "date": {
                        "type": "string",
                        "description": "会议日期，格式 YYYY-MM-DD",
                    },
                    "start_time": {
                        "type": "string",
                        "description": "开始时间，格式 HH:MM，如 14:00",
                    },
                    "end_time": {
                        "type": "string",
                        "description": "结束时间，格式 HH:MM，如 16:00",
                    },
                    "topic": {
                        "type": "string",
                        "description": "会议主题",
                    },
                    "attendees": {
                        "type": "string",
                        "description": "参会人员，逗号分隔",
                    },
                },
                "required": ["room", "date", "start_time", "end_time", "topic"],
            },
            func=_book_room_impl,
            require_confirmation=True,
            tags=["meeting", "room", "schedule"],
        )
    )
