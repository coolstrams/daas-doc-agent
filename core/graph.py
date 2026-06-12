"""LangGraph 状态机组装 — 构建完整的 Agent 图"""

from typing import Annotated, Any, Literal

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict

from core.config import config
from core.nodes.intent_analysis import intent_analysis_node
from core.nodes.clarification import clarification_node
from core.nodes.knowledge_retrieval import knowledge_retrieval_node
from core.nodes.answer_generation import answer_generation_node
from core.nodes.tool_execution import tool_execution_node
from core.nodes.chitchat_response import chitchat_response_node


# ── State Schema ─────────────────────────────────────────────
class GraphState(TypedDict, total=False):
    """LangGraph 共享状态 Schema"""

    messages: Annotated[list[BaseMessage], add_messages]
    intent: dict | None
    retrieved_docs: list[dict[str, Any]]
    tool_result: dict[str, Any] | None
    final_response: str
    clarification_count: int
    pending_confirmation: dict[str, Any] | None
    error: str | None


# ── Routing ──────────────────────────────────────────────────

def route_by_intent(state: GraphState) -> Literal[
    "clarification", "knowledge_retrieval", "tool_execution", "chitchat_response"
]:
    """根据意图类型路由到下一个节点"""
    intent = state.get("intent", {})
    if not intent:
        return "chitchat_response"

    intent_type = intent.get("intent_type", "chitchat")

    # 澄清轮次超限 → 直接给兜底回复（不走 clarification 循环）
    clarification_count = state.get("clarification_count", 0)
    if intent_type == "unclear" and clarification_count >= config.MAX_CLARIFICATION_ROUNDS:
        return "chitchat_response"  # 会在 intent_analysis 中先设为 chitchat 兜底

    route_map = {
        "unclear": "clarification",
        "qa": "knowledge_retrieval",
        "action": "tool_execution",
        "chitchat": "chitchat_response",
    }
    return route_map.get(intent_type, "chitchat_response")


# ── Graph Construction ───────────────────────────────────────

def build_agent_graph() -> StateGraph:
    """
    构建 Agent 状态机:

    START → intent_analysis ──┬── unclear ──→ clarification ──→ intent_analysis (loop)
                              ├── qa ────────→ knowledge_retrieval → answer_generation → END
                              ├── action ─────→ tool_execution → END
                              └── chitchat ───→ chitchat_response → END

    澄清循环最多 MAX_CLARIFICATION_ROUNDS 轮，
    超限后 intent_analysis 自动降级为 chitchat 并给出引导提示。
    """
    builder = StateGraph(GraphState)

    # 注册节点
    builder.add_node("intent_analysis", intent_analysis_node)
    builder.add_node("clarification", clarification_node)
    builder.add_node("knowledge_retrieval", knowledge_retrieval_node)
    builder.add_node("answer_generation", answer_generation_node)
    builder.add_node("tool_execution", tool_execution_node)
    builder.add_node("chitchat_response", chitchat_response_node)
    # 入口
    builder.add_edge(START, "intent_analysis")

    # 意图路由
    builder.add_conditional_edges(
        "intent_analysis",
        route_by_intent,
        {
            "clarification": "clarification",
            "knowledge_retrieval": "knowledge_retrieval",
            "tool_execution": "tool_execution",
            "chitchat_response": "chitchat_response",
        },
    )

    # 澄清后回到意图分析
    builder.add_edge("clarification", "intent_analysis")

    # RAG 链: 检索 → 生成 → 结束
    builder.add_edge("knowledge_retrieval", "answer_generation")
    builder.add_edge("answer_generation", END)

    # 工具执行 → 结束
    builder.add_edge("tool_execution", END)

    # 闲聊 → 结束
    builder.add_edge("chitchat_response", END)

    return builder.compile(checkpointer=MemorySaver())


# ── Runner ───────────────────────────────────────────────────

_agent_graph = None


def get_agent_graph() -> StateGraph:
    """获取全局单例 Agent 图"""
    global _agent_graph
    if _agent_graph is None:
        _agent_graph = build_agent_graph()
    return _agent_graph


async def run_agent(
    message: str,
    session_id: str = "default",
) -> dict:
    """
    运行 Agent，返回最终状态。

    参数:
        message: 用户消息
        session_id: 会话 ID (对应 LangGraph thread_id)

    返回:
        包含 final_response 的完整状态字典
    """
    from langchain_core.messages import HumanMessage

    graph = get_agent_graph()
    config_ = {"configurable": {"thread_id": session_id}}

    inputs: GraphState = {"messages": [HumanMessage(content=message)]}

    result = await graph.ainvoke(inputs, config_)
    return result


async def run_agent_stream(
    message: str,
    session_id: str = "default",
):
    """
    流式运行 Agent，yield 每个事件。

    用法:
        async for event in run_agent_stream("你好", "session_1"):
            print(event)
    """
    from langchain_core.messages import HumanMessage

    graph = get_agent_graph()
    config_ = {"configurable": {"thread_id": session_id}}

    inputs: GraphState = {"messages": [HumanMessage(content=message)]}

    async for event in graph.astream_events(inputs, config_, version="v2"):
        yield event
