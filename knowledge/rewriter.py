"""查询改写 — 优化检索召回率

策略:
1. LLM 改写: 将口语化问题转为更适合检索的查询
2. 多查询生成: 从不同角度生成多个查询
3. 关键词提取: 提取核心关键词兜底
"""

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from llm.factory import get_llm

logger = logging.getLogger(__name__)

REWRITE_PROMPT = """将下面的用户问题改写为更适合知识库检索的查询语句。
规则:
- 提取核心概念和关键词
- 将口语化表达转为正式的企业术语
- 保持原意，不要添加额外信息
- 只输出改写后的查询，不要解释

用户问题: {query}
改写查询:"""

MULTI_QUERY_PROMPT = """为下面的用户问题生成2-3个不同角度的检索查询，提高召回率。
用 JSON 数组格式输出。

用户问题: {query}
输出格式: ["查询1", "查询2", "查询3"]
"""


async def rewrite_query(query: str) -> str:
    """LLM 查询改写 — 口语→检索语"""
    llm = get_llm()
    try:
        resp = await llm.ainvoke([
            HumanMessage(content=REWRITE_PROMPT.format(query=query))
        ])
        rewritten = resp.content if hasattr(resp, "content") else str(resp)
        rewritten = rewritten.strip()
        logger.debug(f"查询改写: '{query}' → '{rewritten[:80]}'")
        return rewritten if rewritten else query
    except Exception as e:
        logger.warning(f"查询改写失败: {e}")
        return query


async def generate_multi_queries(query: str, max_queries: int = 3) -> list[str]:
    """生成多个检索查询以提高召回率"""
    llm = get_llm()
    try:
        resp = await llm.ainvoke([
            HumanMessage(content=MULTI_QUERY_PROMPT.format(query=query))
        ])
        import json
        raw = resp.content if hasattr(resp, "content") else str(resp)
        # 提取 JSON 数组
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start >= 0 and end > start:
            queries = json.loads(raw[start:end])
            return queries[:max_queries]
        return [query]
    except Exception as e:
        logger.warning(f"多查询生成失败: {e}")
        return [query]


async def extract_keywords(query: str, max_keywords: int = 5) -> list[str]:
    """从查询中提取关键词 (简单规则 + LLM 兜底)"""
    # 简单规则: 按分隔符拆
    import re
    # 移除常见停用词
    stopwords = {"请问", "如何", "怎么", "什么", "是", "的", "吗", "呢", "吧", "在", "和", "与", "或"}
    words = re.split(r"[，。！？\s,.;:!?\n]+", query)
    keywords = [w for w in words if len(w) >= 2 and w not in stopwords]
    if keywords:
        return keywords[:max_keywords]

    # LLM 兜底
    llm = get_llm()
    try:
        resp = await llm.ainvoke([
            HumanMessage(content=f"提取以下问题中最重要的 {max_keywords} 个关键词，用逗号分隔:\n{query}")
        ])
        raw = resp.content if hasattr(resp, "content") else str(resp)
        return [k.strip() for k in raw.split(",") if k.strip()][:max_keywords]
    except Exception:
        return [query]
