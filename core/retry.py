"""LLM 调用重试 + 降级兜底"""

import asyncio
import logging
from functools import wraps
from typing import Any, Callable, Awaitable, TypeVar

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Awaitable[Any]])

# ── 重试配置 ───────────────────────────────────────────────

MAX_RETRIES = 3
BASE_DELAY = 1.0          # 初始延迟 (秒)
MAX_DELAY = 10.0           # 最大延迟
RETRYABLE_ERRORS = (
    "timeout",
    "rate_limit",
    "service_unavailable",
    "connection",
    "internal_server_error",
    "server_error",
    "503",
    "502",
    "429",
    "504",
)


def is_retryable(error: Exception) -> bool:
    """判断是否为可重试的错误"""
    msg = str(error).lower()
    return any(e in msg for e in RETRYABLE_ERRORS)


async def retry_async(
    func: Callable[..., Awaitable[Any]],
    *args,
    max_retries: int = MAX_RETRIES,
    base_delay: float = BASE_DELAY,
    **kwargs,
) -> Any:
    """异步重试执行，指数退避"""
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            last_error = e
            if attempt == max_retries or not is_retryable(e):
                raise

            delay = min(base_delay * (2 ** attempt), MAX_DELAY)
            logger.warning(
                f"重试 {attempt + 1}/{max_retries}，等待 {delay:.1f}s — 原因: {e}"
            )
            await asyncio.sleep(delay)

    raise last_error  # type: ignore[misc]


# ── 节点异常包裹 ────────────────────────────────────────────

def node_fallback(fallback_response: str):
    """装饰器: 节点执行异常时返回降级响应

    用法:
        @node_fallback("意图识别暂不可用，请稍后再试")
        async def intent_analysis_node(state): ...
    """
    def decorator(func: F) -> F:
        @wraps(func)
        async def wrapper(state, *args, **kwargs):
            try:
                return await func(state, *args, **kwargs)
            except Exception as e:
                logger.exception(f"节点 [{func.__name__}] 异常: {e}")
                return {
                    "final_response": fallback_response,
                    "error": f"{func.__name__}: {e}",
                }
        return wrapper  # type: ignore[return-value]
    return decorator
