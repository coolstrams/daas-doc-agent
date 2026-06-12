"""闲聊回复节点 — 处理寒暄、自我介绍等"""

from langchain_core.messages import AIMessage, HumanMessage
from core.state import AgentState
from llm.factory import get_llm
from llm.prompts import CHITCHAT_PROMPT


async def chitchat_response_node(state: AgentState) -> dict:
    """
    闲聊回复节点:
    1. 从对话历史中提取上下文
    2. 生成友好的闲聊回复
    """
    if not isinstance(state, AgentState):
        state = AgentState(state)

    # 如果已有用户可见的回复（如取消确认消息），不再生成
    if state.get("final_response", "").strip():
        return {}

    query = state.messages[-1].content if state.messages else "你好"

    # 构建对话历史
    history_parts = []
    for msg in state.messages[:-1]:
        role = "用户" if isinstance(msg, HumanMessage) else "助手"
        history_parts.append(f"{role}: {msg.content}")
    history = "\n".join(history_parts[-6:])

    llm = get_llm()
    prompt = CHITCHAT_PROMPT.format(history=history or "(新会话)", query=query)

    response = await llm.ainvoke([HumanMessage(content=prompt)])
    reply = response.content if hasattr(response, "content") else str(response)

    return {"final_response": reply}
