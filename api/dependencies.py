"""FastAPI 依赖注入"""

from tools.registry import ToolRegistry
from tools import init_tools
from memory.database import init_db


async def on_startup():
    """应用启动时初始化"""
    init_tools()  # 注册所有内置工具
    await init_db()  # 创建数据库表


async def on_shutdown():
    """应用关闭时清理"""
    from memory.database import close_db
    await close_db()


def get_tool_registry() -> ToolRegistry:
    return ToolRegistry()
