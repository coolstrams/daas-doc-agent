"""需求澄清节点 — 引导用户补充信息"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from core.config import config
from core.state import AgentState
from llm.factory import get_llm
from llm.prompts import CLARIFICATION_PROMPT


async def clarification_node(state: AgentState) -> dict:
    """
    需求澄清节点:
    1. 根据 intent.clarification_needed 生成引导性回复
    2. 增加澄清轮次计数
    3. 超过最大轮次 → 走 fallback
    """
    if not isinstance(state, AgentState):
        state = AgentState(state)

    count = state.clarification_count + 1
    intent = state.intent

    if intent is None:
        clarification_text = "请问您需要什么帮助？可以告诉我更多细节吗？"
    else:
        clarification_text = intent.clarification_needed or "能再详细描述一下您的需求吗？"

    # 超过最大轮次，不再追问，直接返回兜底提示
    if count > config.MAX_CLARIFICATION_ROUNDS:
        return {
            "final_response": (
                "抱歉，我仍然无法确定您的需求。请尝试用不同的方式描述，例如：\n"
                "- 提问: 「什么是XX制度」\n"
                "- 操作: 「帮我发邮件给张三」\n"
                "- 查询: 「查李四的电话号码」"
            ),
            "clarification_count": count,
        }

    # 构建上下文
    history_msgs = []
    for msg in state.messages:
        role = "用户" if isinstance(msg, HumanMessage) else "助手"
        history_msgs.append(f"{role}: {msg.content}")
    history_text = "\n".join(history_msgs[-10:])

    llm = get_llm()
    prompt = CLARIFICATION_PROMPT.format(
        clarification_needed=clarification_text,
        history=history_text,
    )

    response = await llm.ainvoke([HumanMessage(content=prompt)])

    return {
        "final_response": response.content if hasattr(response, "content") else str(response),
        "clarification_count": count,
    }
