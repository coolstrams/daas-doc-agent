"""通讯录工具 — 查询联系人信息

Mock: 返回模拟数据
生产: 替换 _search_contact_impl 为 LDAP / HR 系统 API 调用
"""

import logging
from datetime import datetime

from tools.base import ToolDefinition
from tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

# ── Mock 数据 ──────────────────────────────────────────────

_MOCK_CONTACTS = {
    "张三": {
        "name": "张三",
        "phone": "138-0000-0001",
        "email": "zhangsan@company.com",
        "department": "技术部",
        "position": "高级工程师",
    },
    "李四": {
        "name": "李四",
        "phone": "138-0000-0002",
        "email": "lisi@company.com",
        "department": "产品部",
        "position": "产品经理",
    },
    "王五": {
        "name": "王五",
        "phone": "138-0000-0003",
        "email": "wangwu@company.com",
        "department": "人事部",
        "position": "HR 主管",
    },
}


# ── 实现层 ─────────────────────────────────────────────────

async def _search_contact_impl(name: str) -> dict:
    """
    Mock 实现 — 返回模拟通讯录数据。
    接入真实服务 (LDAP / HR API / 企业微信) 时替换此函数体。

    真实接入示例:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{HR_API}/contacts?name={name}")
            return resp.json()
    """
    logger.info(f"[MOCK] 查询联系人: {name}")
    contact = _MOCK_CONTACTS.get(name)
    if contact:
        return {
            "found": True,
            "contact": contact,
            "message": f"已找到 {name}: {contact['department']} {contact['position']}, 电话: {contact['phone']}, 邮箱: {contact['email']}",
        }
    return {
        "found": False,
        "contact": None,
        "message": f"未找到 '{name}' 的联系方式，请检查姓名是否正确",
    }


# ── 工具注册 ──────────────────────────────────────────────

def register_contact_tool():
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="search_contact",
            description="在通讯录中根据姓名查找联系人信息，返回电话、邮箱、部门、职位",
            parameters_schema={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "联系人姓名，如 张三",
                    },
                },
                "required": ["name"],
            },
            func=_search_contact_impl,
            require_confirmation=False,
            tags=["contact", "hr"],
        )
    )


# ── 入口 ──────────────────────────────────────────────────

async def search_contact(name: str) -> dict:
    """直接调用 (跳过注册中心)"""
    return await _search_contact_impl(name=name)
