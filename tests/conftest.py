"""测试配置 — 共享 fixture"""

import pytest
from core.graph import build_agent_graph, get_agent_graph
from langchain_core.messages import HumanMessage, AIMessage


@pytest.fixture
def graph():
    """每次都创建新的图实例（隔离测试）"""
    return build_agent_graph()


@pytest.fixture
def session_id():
    return "test_session"


@pytest.fixture
def user_message():
    """创建一个用户消息"""
    def _make(content: str) -> HumanMessage:
        return HumanMessage(content=content)
    return _make


@pytest.fixture
def mock_history():
    """创建模拟的多轮对话历史"""
    return [
        HumanMessage(content="你好"),
        AIMessage(content="你好！有什么可以帮你的？"),
        HumanMessage(content="我想了解一下公司制度"),
        AIMessage(content="好的，请问你想了解哪方面的制度呢？比如考勤、报销、休假等。"),
    ]
