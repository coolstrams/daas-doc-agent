"""邮件工具 — 发送邮件

Mock: 模拟发送，打印日志
生产: 替换 _send_email_impl 为真实 SMTP / API 调用
"""

import logging
from datetime import datetime

from tools.base import ToolDefinition
from tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


# ── 实现层 (替换此函数即可接入真实邮件服务) ──────────────

async def _send_email_impl(to: str, subject: str, body: str) -> dict:
    """
    Mock 实现 — 模拟邮件发送。
    接入真实服务时替换此函数体即可，不需要改 ToolDefinition。

    真实接入示例:
        import aiosmtplib
        await aiosmtplib.send(
            message=...,
            hostname=SMTP_HOST,
            port=SMTP_PORT,
            username=SMTP_USER,
            password=SMTP_PASS,
        )
    """
    logger.info(f"[MOCK] 发送邮件 → {to} | 主题: {subject}")
    return {
        "message": f"邮件已发送成功",
        "to": to,
        "subject": subject,
        "sent_at": datetime.now().isoformat(),
        "mock": True,
    }


# ── 工具注册 ──────────────────────────────────────────────

def register_email_tool():
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="send_email",
            description="发送邮件给指定收件人，需要提供收件人邮箱、邮件主题和正文内容",
            parameters_schema={
                "type": "object",
                "properties": {
                    "to": {
                        "type": "string",
                        "description": "收件人邮箱地址，如 zhangsan@company.com",
                    },
                    "subject": {
                        "type": "string",
                        "description": "邮件主题",
                    },
                    "body": {
                        "type": "string",
                        "description": "邮件正文内容",
                    },
                },
                "required": ["to", "subject", "body"],
            },
            func=_send_email_impl,
            require_confirmation=True,  # 发送前需用户确认
            tags=["email", "communication"],
        )
    )


# ── 入口 ──────────────────────────────────────────────────

async def send_email(to: str, subject: str, body: str) -> dict:
    """直接调用 (跳过注册中心)"""
    return await _send_email_impl(to=to, subject=subject, body=body)
