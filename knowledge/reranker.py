"""重排序模块 — 提升检索结果的相关性

支持两种策略:
1. CrossEncoder (BGE Reranker / BCEmbedding) — 高精度
2. Score-based (内置) — 零依赖降级
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)

# ── 尝试加载 CrossEncoder ───────────────────────────────────

_RERANKER = None


def _try_load_reranker(model_name: str = "BAAI/bge-reranker-base"):
    """懒加载 BGE Reranker"""
    global _RERANKER
    if _RERANKER is not None:
        return _RERANKER

    try:
        from sentence_transformers import CrossEncoder
        _RERANKER = CrossEncoder(model_name)
        logger.info(f"已加载重排序模型: {model_name}")
    except ImportError:
        logger.info("sentence_transformers 未安装，使用 score-based 重排序")
    except Exception as e:
        logger.warning(f"重排序模型加载失败: {e}，降级为 score-based")
    return _RERANKER


# ── 重排序 ──────────────────────────────────────────────────


async def rerank(
    query: str,
    docs: list[dict[str, Any]],
    top_k: int = 5,
    model_name: str = "BAAI/bge-reranker-base",
) -> list[dict[str, Any]]:
    """对检索结果重排序，返回 top_k

    参数:
        query: 用户问题
        docs: 向量检索结果列表 [{content, score, ...}]
        top_k: 保留条数
    """
    if not docs:
        return docs

    model = _try_load_reranker(model_name)

    if model is not None:
        return await _cross_encoder_rerank(model, query, docs, top_k)
    else:
        return _score_based_rerank(query, docs, top_k)


async def _cross_encoder_rerank(model, query: str, docs: list[dict], top_k: int) -> list[dict]:
    """CrossEncoder 重排序"""
    pairs = [[query, doc["content"]] for doc in docs]
    try:
        scores = model.predict(pairs, show_progress_bar=False)
        for doc, score in zip(docs, scores):
            doc["rerank_score"] = float(score)
        docs.sort(key=lambda d: d.get("rerank_score", 0), reverse=True)
    except Exception as e:
        logger.warning(f"CrossEncoder 重排序失败: {e}，降级为 score-based")
        return _score_based_rerank(query, docs, top_k)
    return docs[:top_k]


def _score_based_rerank(query: str, docs: list[dict], top_k: int) -> list[dict]:
    """基于向量得分 + 关键词匹配的重排序 (零依赖)"""
    query_keywords = set(query)

    for doc in docs:
        content = doc.get("content", "")
        # 简单 keyword boost: 内容命中查询关键词加分
        content_words = set(content)
        overlap = len(query_keywords & content_words)
        doc["rerank_score"] = doc.get("score", 0) + overlap * 0.01

    docs.sort(key=lambda d: d.get("rerank_score", 0), reverse=True)
    return docs[:top_k]
