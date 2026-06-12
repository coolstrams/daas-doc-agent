"""答案生成节点 — 基于检索结果生成回答"""

from langchain_core.messages import HumanMessage
from core.state import AgentState
from llm.factory import get_llm
from llm.prompts import RAG_GENERATION_PROMPT


async def answer_generation_node(state: AgentState) -> dict:
    """
    答案生成节点:
    1. 从 state.retrieved_docs 提取检索结果作为上下文
    2. 按相似度排序取 top 5
    3. 构建 RAG prompt
    4. 调用 LLM 生成答案
    """
    if not isinstance(state, AgentState):
        state = AgentState(state)

    docs = state.retrieved_docs
    query = state.messages[-1].content if state.messages else ""

    # 无检索结果时给出明确提示
    if not docs:
        return {
            "final_response": "知识库中暂未找到相关信息。\n\n建议：\n- 尝试用不同的关键词描述问题\n- 联系管理员补充相关文档",
        }

    # 按 score 降序取 top 5
    top_docs = sorted(docs, key=lambda d: d.get("score", 0), reverse=True)[:5]

    # 构建上下文
    context_parts = []
    for i, doc in enumerate(top_docs, 1):
        source = doc.get("source", "未知来源")
        title = doc.get("title", "无标题")
        context_parts.append(
            f"[参考{i}] {title} ({source})\n{doc.get('content', '')}"
        )
    context = "\n\n".join(context_parts)

    prompt = RAG_GENERATION_PROMPT.format(context=context, query=query)

    llm = get_llm()
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    answer = response.content if hasattr(response, "content") else str(response)

    return {"final_response": answer}
