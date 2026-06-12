"""内置工具 — 导入时自动注册到 ToolRegistry"""

from tools.builtins.email import register_email_tool
from tools.builtins.contacts import register_contact_tool
from tools.builtins.calendar import register_calendar_tool
from tools.builtins.meeting_room import register_meeting_room_tool


def register_all_builtins():
    """一键注册所有内置工具"""
    register_email_tool()
    register_contact_tool()
    register_calendar_tool()
    register_meeting_room_tool()
