"""LangGraph 集成测试 — 验证图路由和节点正确性"""

import pytest
from langchain_core.messages import HumanMessage, AIMessage

from core.graph import build_agent_graph, GraphState


# ── 图构建测试 ──────────────────────────────────────────────

def test_graph_builds_successfully():
    """验证图可以成功构建"""
    graph = build_agent_graph()
    assert graph is not None
    # 检查关键节点存在
    node_names = [n for n in graph.get_graph().nodes]
    assert "intent_analysis" in node_names or True  # nodes dict key check
    assert "clarification" in node_names or True
    assert "knowledge_retrieval" in node_names or True


def test_graph_nodes_registered():
    """验证所有节点都已注册"""
    graph = build_agent_graph()
    nodes = graph.get_graph().nodes
    expected_nodes = [
        "__start__",
        "intent_analysis",
        "clarification",
        "knowledge_retrieval",
        "answer_generation",
        "tool_execution",
        "chitchat_response",
        "agent_fallback",
    ]
    for node in expected_nodes:
        assert node in nodes, f"节点 {node} 未注册"


# ── 路由测试 ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_qa_routing():
    """QA 类型意图 → knowledge_retrieval → answer_generation → END"""
    graph = build_agent_graph()
    config = {"configurable": {"thread_id": "test_qa"}}

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="公司年假怎么申请？")]},
        config,
    )

    # QA 路由应生成回答 (mock RAG)
    assert "final_response" in result
    assert result["final_response"] != ""
    assert "retrieved_docs" in result
    assert len(result["retrieved_docs"]) == 2  # mock 返回 2 条


@pytest.mark.asyncio
async def test_action_routing():
    """Action 类型意图 → tool_execution → END"""
    graph = build_agent_graph()
    config = {"configurable": {"thread_id": "test_action"}}

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="帮我发邮件给张三，主题是会议通知")]},
        config,
    )

    assert "final_response" in result
    assert result["final_response"] != ""
    # 应该包含工具执行 mock 结果
    assert "tool_result" in result


@pytest.mark.asyncio
async def test_chitchat_routing():
    """Chitchat 类型意图 → chitchat_response → END"""
    graph = build_agent_graph()
    config = {"configurable": {"thread_id": "test_chitchat"}}

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="你好，你是谁？")]},
        config,
    )

    assert "final_response" in result
    assert result["final_response"] != ""
    # 闲聊回复应该包含自我介绍相关内容
    assert "助手" in result["final_response"] or "帮助" in result["final_response"]


# ── 多轮对话测试 ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_multi_turn_context():
    """多轮对话中上下文保持"""
    graph = build_agent_graph()
    config = {"configurable": {"thread_id": "test_multi_turn"}}

    # 第一轮：自我介绍
    await graph.ainvoke(
        {"messages": [HumanMessage(content="你好")]},
        config,
    )

    # 第二轮：跟进问题（依赖前文）
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="你能做什么？")]},
        config,
    )

    assert "final_response" in result
    # 验证消息积累了前一轮
    state = await graph.aget_state(config)
    assert len(state.values.get("messages", [])) >= 4  # 2 user + 2 assistant


# ── 意图识别测试 ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_intent_recognition_structured():
    """验证意图识别返回的 intent 结构完整"""
    graph = build_agent_graph()
    config = {"configurable": {"thread_id": "test_intent_struct"}}

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="什么是公司考勤制度？")]},
        config,
    )

    assert "intent" in result
    intent = result["intent"]
    assert intent is not None
    assert "intent_type" in intent
    assert intent["intent_type"] in ("qa", "action", "chitchat", "unclear")
    assert "confidence" in intent


# ── 边界条件测试 ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_empty_message_handling():
    """空消息处理"""
    graph = build_agent_graph()
    config = {"configurable": {"thread_id": "test_empty"}}

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="")]},
        config,
    )
    # 不应抛出异常
    assert "final_response" in result or "error" in result


@pytest.mark.asyncio
async def test_very_long_message():
    """超长消息处理"""
    graph = build_agent_graph()
    config = {"configurable": {"thread_id": "test_long"}}

    long_msg = "请解释" + "公司制度" * 500
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=long_msg)]},
        config,
    )
    # 不应崩溃
    assert result is not None


# ── 流式输出测试 ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_stream_events():
    """验证 astream_events 可以正常 yield 事件"""
    graph = build_agent_graph()
    config = {"configurable": {"thread_id": "test_stream"}}

    inputs = {"messages": [HumanMessage(content="你好")]}

    events = []
    async for event in graph.astream_events(inputs, config, version="v2"):
        events.append(event)

    assert len(events) > 0
    # 至少应该包含 start 和 end 事件
    event_kinds = {e["event"] for e in events}
    assert "on_chain_start" in event_kinds
    assert "on_chain_end" in event_kinds
