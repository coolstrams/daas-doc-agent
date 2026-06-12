"""对话上下文管理器 — Token 计数 + 摘要压缩 + 窗口管理"""

import logging
from typing import Sequence

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_core.language_models import BaseChatModel

from llm.factory import get_llm

logger = logging.getLogger(__name__)

# ── Token 估算 ─────────────────────────────────────────────
# 中文场景 tiktoken 不准，用字符数近似: 1 token ≈ 1.5 中文字符 ≈ 4 英文字符

CHARS_PER_TOKEN_CN = 1.5
CHARS_PER_TOKEN_EN = 4.0

MAX_CONTEXT_TOKENS = 6000          # 总上下文上限
MAX_HISTORY_TOKENS = 3000          # 对话历史上限
SUMMARY_TRIGGER_TOKENS = 4000       # 超过此值触发摘要
KEEP_RECENT_MESSAGES = 6           # 摘要时保留最近 N 条


def estimate_tokens(text: str) -> int:
    """粗略估算 token 数 (中文友好)"""
    cn_chars = sum(1 for c in text if '一' <= c <= '鿿')
    en_chars = len(text) - cn_chars
    return int(cn_chars / CHARS_PER_TOKEN_CN + en_chars / CHARS_PER_TOKEN_EN)


def estimate_message_tokens(msg: BaseMessage) -> int:
    """估算单条消息的 token 数"""
    content = msg.content if isinstance(msg.content, str) else str(msg.content)
    return estimate_tokens(content) + 4  # role overhead


def estimate_total_tokens(messages: Sequence[BaseMessage]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


# ── 摘要生成 ───────────────────────────────────────────────

SUMMARY_PROMPT = """请用1-2句话总结以下对话的要点，保留关键信息：

{conversation}

摘要:"""


async def generate_summary(messages: Sequence[BaseMessage]) -> str:
    """用 LLM 生成对话摘要"""
    llm = get_llm()
    text = "\n".join(
        f"{'用户' if isinstance(m, HumanMessage) else '助手'}: {m.content}"
        for m in messages
    )
    prompt = SUMMARY_PROMPT.format(conversation=text)
    try:
        resp = await llm.ainvoke([HumanMessage(content=prompt)])
        return resp.content if hasattr(resp, "content") else str(resp)
    except Exception as e:
        logger.warning(f"摘要生成失败: {e}")
        return _fallback_summary(messages)


def _fallback_summary(messages: Sequence[BaseMessage]) -> str:
    """兜底摘要 — 取首尾消息"""
    if not messages:
        return "无历史对话"
    first = messages[0].content[:100] if messages else ""
    last = messages[-1].content[:100] if len(messages) > 1 else ""
    return f"用户提到了: {first}..." + (f"最后讨论了: {last}" if last else "")


# ── 上下文管理器 ────────────────────────────────────────────

class ConversationManager:
    """管理多轮对话上下文窗口"""

    def __init__(
        self,
        max_context_tokens: int = MAX_CONTEXT_TOKENS,
        max_history_tokens: int = MAX_HISTORY_TOKENS,
        keep_recent: int = KEEP_RECENT_MESSAGES,
    ):
        self.max_context_tokens = max_context_tokens
        self.max_history_tokens = max_history_tokens
        self.keep_recent = keep_recent
        self._summary: str | None = None

    async def build_context(
        self,
        messages: list[BaseMessage],
        system_prompt: str | None = None,
    ) -> list[BaseMessage]:
        """
        构建优化后的 LLM 上下文:
        1. 系统提示词 (如有)
        2. 历史摘要 (如有)
        3. 最近的完整消息
        """
        if not messages:
            return []

        total = estimate_total_tokens(messages)
        logger.debug(f"上下文 token 估算: {total} (共 {len(messages)} 条消息)")

        # 未超限 → 直接返回
        if total <= self.max_history_tokens:
            result = list(messages)
            if system_prompt:
                result.insert(0, SystemMessage(content=system_prompt))
            return result

        # 超限 → 摘要压缩
        split_idx = max(0, len(messages) - self.keep_recent)
        old_messages = messages[:split_idx]
        recent_messages = messages[split_idx:]

        # 生成摘要
        summary = await generate_summary(old_messages)
        self._summary = summary

        # 构建新的上下文
        result: list[BaseMessage] = []
        if system_prompt:
            result.append(SystemMessage(content=system_prompt))
        result.append(SystemMessage(content=f"[历史对话摘要] {summary}"))
        result.extend(recent_messages)

        new_total = estimate_total_tokens(result)
        logger.debug(f"压缩后 token 估算: {new_total} (摘要了 {len(old_messages)} 条消息)")

        return result

    @property
    def summary(self) -> str | None:
        return self._summary

    def reset(self):
        self._summary = None
