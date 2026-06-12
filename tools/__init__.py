"""工具模块"""

from tools.base import ToolDefinition, ToolResult
from tools.registry import ToolRegistry


def init_tools():
    """初始化工具系统 — 注册所有内置工具"""
    from tools.builtins import register_all_builtins
    register_all_builtins()
