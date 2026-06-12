"""监控埋点 — 性能追踪 + Token 用量统计"""

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("daas-doc-agent.metrics")


# ── Token 用量 ─────────────────────────────────────────────


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: "TokenUsage"):
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class RequestMetrics:
    """单次请求的性能指标"""

    request_id: str = ""
    node_timings: dict[str, float] = field(default_factory=dict)  # node_name → elapsed_ms
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    intent_type: str = ""
    has_rag: bool = False
    has_tool_call: bool = False
    total_elapsed_ms: float = 0.0
    error: str | None = None
    session_id: str = ""


# 全局累计 (会话级生命周期)
_usage_total = TokenUsage()
_request_count = 0


def record_llm_usage(llm_response: Any):
    """从 LLM response 中提取并记录 token 用量"""
    global _usage_total
    try:
        usage = None
        # OpenAI/DashScope 格式
        if hasattr(llm_response, "response_metadata"):
            meta = llm_response.response_metadata
            usage_data = meta.get("token_usage", {})
            if usage_data:
                usage = TokenUsage(
                    prompt_tokens=usage_data.get("prompt_tokens", 0),
                    completion_tokens=usage_data.get("completion_tokens", 0),
                    total_tokens=usage_data.get("total_tokens", 0),
                )
        elif hasattr(llm_response, "usage_metadata"):
            meta = llm_response.usage_metadata
            usage = TokenUsage(
                prompt_tokens=meta.get("input_tokens", 0),
                completion_tokens=meta.get("output_tokens", 0),
                total_tokens=meta.get("total_tokens", 0),
            )

        if usage:
            _usage_total.add(usage)
            logger.debug(f"Token 用量: {usage.to_dict()}")
    except Exception:
        pass


def get_total_usage() -> dict:
    return _usage_total.to_dict()


def increment_request_count():
    global _request_count
    _request_count += 1


def get_request_count() -> int:
    return _request_count


# ── 节点计时 ────────────────────────────────────────────────


@contextmanager
def track_node(node_name: str, metrics: RequestMetrics | None = None):
    """上下文管理器: 追踪节点执行耗时

    用法:
        with track_node("intent_analysis", metrics):
            result = await intent_analysis_node(state)
    """
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed = (time.perf_counter() - t0) * 1000
        if metrics:
            metrics.node_timings[node_name] = elapsed
        logger.debug(f"[{node_name}] {elapsed:.0f}ms")


# ── 请求级指标 ──────────────────────────────────────────────


def new_request_metrics(request_id: str, session_id: str = "") -> RequestMetrics:
    return RequestMetrics(request_id=request_id, session_id=session_id)


def finalize_metrics(metrics: RequestMetrics):
    """请求完成时记录汇总指标"""
    logger.info(
        f"[{metrics.request_id}] 请求完成 | "
        f"意图: {metrics.intent_type} | "
        f"RAG: {metrics.has_rag} | "
        f"工具: {metrics.has_tool_call} | "
        f"耗时: {metrics.total_elapsed_ms:.0f}ms | "
        f"节点: {metrics.node_timings}"
    )
    if metrics.error:
        logger.error(f"[{metrics.request_id}] 错误: {metrics.error}")
    increment_request_count()
