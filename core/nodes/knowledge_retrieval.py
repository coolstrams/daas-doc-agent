"""知识检索节点 — 从 Milvus 知识库检索相关文档"""

import logging
from core.state import AgentState
from knowledge.embedder import EmbeddingPipeline

logger = logging.getLogger(__name__)


async def knowledge_retrieval_node(state: AgentState) -> dict:
    if not isinstance(state, AgentState):
        state = AgentState(state)

    # intent_analysis 已检索过 → 直接用, 不再重复搜索
    existing_docs = state.retrieved_docs
    if existing_docs:
        logger.info(f"使用 intent_analysis 预检索结果: {len(existing_docs)} 条")
        return {"retrieved_docs": existing_docs}

    intent = state.intent
    query = ""

    if intent and intent.entities:
        keywords = intent.entities.get("keywords", [])
        topic = intent.entities.get("topic", "")
        query = topic or " ".join(keywords) if keywords else ""

    if not query and state.messages:
        query = state.messages[-1].content

    logger.info(f"检索查询: query={query!r}")

    if not query:
        logger.warning("检索查询为空")
        return {"retrieved_docs": [], "error": "empty_query"}

    try:
        pipeline = EmbeddingPipeline()
        docs = await pipeline.search(query=query, top_k=20)
        logger.info(f"检索结果: {len(docs)} 条, top_score={docs[0]['score']:.3f}" if docs else "检索结果: 0 条")
        return {"retrieved_docs": docs}

    except Exception as e:
        logger.exception(f"检索失败: {e}")
        return {"retrieved_docs": [], "error": f"retrieval_failed: {e}"}
