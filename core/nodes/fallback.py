"""兜底节点 — 最终降级回复"""

from core.state import AgentState


async def agent_fallback_node(state: AgentState) -> dict:
    """
    兜底节点:
    当所有流程都无法正常处理时，返回友好的错误提示。
    """
    if not isinstance(state, AgentState):
        state = AgentState(state)

    error = state.error or "未知错误"

    return {
        "final_response": (
            "抱歉，我暂时无法处理您的请求。请稍后再试，或者换一种方式描述您的需求。\n"
            "我支持以下操作：\n"
            "- 知识问答：询问企业制度、流程规范等\n"
            "- 发送邮件：如「帮我发邮件给张三」\n"
            "- 查询通讯录：如「查李四的联系方式」"
        ),
        "error": error,
    }
