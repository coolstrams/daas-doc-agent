"""日程工具 — 查询/创建日程

Mock: 返回模拟日程数据
生产: 替换 _query_calendar_impl 为 Google Calendar / Outlook / 企业日历 API
"""

import logging
from datetime import datetime, timedelta

from tools.base import ToolDefinition
from tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


# ── 实现层 ─────────────────────────────────────────────────

async def _query_calendar_impl(date: str | None = None) -> dict:
    """
    Mock 实现 — 返回模拟日程数据。
    接入真实日历服务时替换此函数体。

    真实接入示例 (Google Calendar):
        from google.oauth2.credentials import Credentials
        service = build("calendar", "v3", credentials=creds)
        events = service.events().list(calendarId="primary", timeMin=...).execute()
    """
    target_date = date or datetime.now().strftime("%Y-%m-%d")
    logger.info(f"[MOCK] 查询日程: {target_date}")

    return {
        "date": target_date,
        "events": [
            {
                "time": "09:00-10:00",
                "title": "晨会 — 技术部站会",
                "location": "3F 会议室 A",
                "attendees": ["张三", "李四"],
            },
            {
                "time": "14:00-15:00",
                "title": "项目评审 — 智能助手 v2.0",
                "location": "线上 (腾讯会议)",
                "attendees": ["王五", "赵六"],
            },
            {
                "time": "16:00-17:30",
                "title": "周报撰写",
                "location": "",
                "attendees": [],
            },
        ],
        "count": 3,
        "message": f"{target_date} 共有 3 个日程安排",
        "mock": True,
    }


# ── 工具注册 ──────────────────────────────────────────────

def register_calendar_tool():
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="query_calendar",
            description="查询指定日期的日程安排，不指定日期则查今天",
            parameters_schema={
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "查询日期，格式 YYYY-MM-DD，不填默认今天",
                    },
                },
                "required": [],
            },
            func=_query_calendar_impl,
            require_confirmation=False,
            tags=["calendar", "schedule"],
        )
    )


# ── 入口 ──────────────────────────────────────────────────

async def query_calendar(date: str | None = None) -> dict:
    """直接调用 (跳过注册中心)"""
    return await _query_calendar_impl(date=date)
