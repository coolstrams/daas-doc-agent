"""Agent 状态定义 — LangGraph 共享状态"""

from typing import Any, Literal
from langchain_core.messages import BaseMessage


class Intent:
    """意图识别结果"""

    def __init__(
        self,
        intent_type: Literal["qa", "action", "chitchat", "unclear"] = "chitchat",
        confidence: float = 0.0,
        entities: dict[str, Any] | None = None,
        clarification_needed: str | None = None,
        target_tool: str | None = None,
        target_params: dict[str, Any] | None = None,
    ):
        self.intent_type = intent_type
        self.confidence = confidence
        self.entities = entities or {}
        self.clarification_needed = clarification_needed
        self.target_tool = target_tool
        self.target_params = target_params

    def to_dict(self) -> dict:
        return {
            "intent_type": self.intent_type,
            "confidence": self.confidence,
            "entities": self.entities,
            "clarification_needed": self.clarification_needed,
            "target_tool": self.target_tool,
            "target_params": self.target_params,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Intent":
        return cls(
            intent_type=data.get("intent_type", "chitchat"),
            confidence=data.get("confidence", 0.0),
            entities=data.get("entities", {}),
            clarification_needed=data.get("clarification_needed"),
            target_tool=data.get("target_tool"),
            target_params=data.get("target_params"),
        )


class AgentState(dict):
    """
    LangGraph Agent 共享状态。

    使用 dict 作为基类以兼容 LangGraph StateGraph。
    通过属性访问器提供类型化读写。

    核心字段:
    - messages: 消息历史 (通过 add_messages reducer 自动合并)
    - intent: 意图识别结果 (Intent)
    - retrieved_docs: RAG 检索到的文档列表
    - tool_result: 工具执行结果
    - final_response: 最终回复文本
    - clarification_count: 澄清轮次计数
    - error: 错误信息
    """

    @property
    def messages(self) -> list[BaseMessage]:
        return self.get("messages", [])

    @messages.setter
    def messages(self, value: list[BaseMessage]):
        self["messages"] = value

    @property
    def intent(self) -> Intent | None:
        data = self.get("intent")
        if data is None:
            return None
        if isinstance(data, Intent):
            return data
        return Intent.from_dict(data)

    @intent.setter
    def intent(self, value: Intent | dict | None):
        if isinstance(value, Intent):
            self["intent"] = value.to_dict()
        else:
            self["intent"] = value

    @property
    def retrieved_docs(self) -> list[dict[str, Any]]:
        return self.get("retrieved_docs", [])

    @retrieved_docs.setter
    def retrieved_docs(self, value: list[dict[str, Any]]):
        self["retrieved_docs"] = value

    @property
    def tool_result(self) -> dict[str, Any] | None:
        return self.get("tool_result")

    @tool_result.setter
    def tool_result(self, value: dict[str, Any] | None):
        self["tool_result"] = value

    @property
    def final_response(self) -> str:
        return self.get("final_response", "")

    @final_response.setter
    def final_response(self, value: str):
        self["final_response"] = value

    @property
    def clarification_count(self) -> int:
        return self.get("clarification_count", 0)

    @clarification_count.setter
    def clarification_count(self, value: int):
        self["clarification_count"] = value

    @property
    def error(self) -> str | None:
        return self.get("error")

    @error.setter
    def error(self, value: str | None):
        self["error"] = value

    @property
    def pending_confirmation(self) -> dict[str, Any] | None:
        return self.get("pending_confirmation")

    @pending_confirmation.setter
    def pending_confirmation(self, value: dict[str, Any] | None):
        self["pending_confirmation"] = value


