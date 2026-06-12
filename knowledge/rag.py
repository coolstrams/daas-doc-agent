"""RAG Pipeline — 检索 + 重排序 + 生成 (Phase 5 优化版)"""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from knowledge.embedder import EmbeddingPipeline
from knowledge.reranker import rerank
from knowledge.rewriter import rewrite_query
from llm.factory import get_llm
from llm.prompts import RAG_GENERATION_PROMPT


class RAGPipeline:
    """完整的 RAG 问答管道

    流程: Query改写 → 向量检索 → 重排序 → LLM生成
    """

    def __init__(
        self,
        embedder: EmbeddingPipeline | None = None,
        llm: BaseChatModel | None = None,
        top_k_retrieval: int = 20,
        top_k_final: int = 5,
        enable_rewrite: bool = True,
        enable_rerank: bool = True,
    ):
        self.embedder = embedder or EmbeddingPipeline()
        self.llm = llm or get_llm()
        self.top_k_retrieval = top_k_retrieval
        self.top_k_final = top_k_final
        self.enable_rewrite = enable_rewrite
        self.enable_rerank = enable_rerank

    async def query(
        self,
        question: str,
        category: str | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """
        执行 RAG 问答

        返回: (answer, sources)
        """
        # 1. 查询改写
        search_query = question
        if self.enable_rewrite:
            search_query = await rewrite_query(question)

        # 2. 向量检索
        filter_expr = f'category == "{category}"' if category else None
        docs = await self.embedder.search(
            query=search_query,
            top_k=self.top_k_retrieval,
            filter_expr=filter_expr,
        )

        if not docs:
            return "知识库中暂未找到相关信息。\n\n建议：\n- 尝试用不同的关键词描述问题\n- 联系管理员补充相关文档", []

        # 3. 重排序
        if self.enable_rerank:
            top_docs = await rerank(question, docs, self.top_k_final)
        else:
            docs.sort(key=lambda d: d.get("score", 0), reverse=True)
            top_docs = docs[: self.top_k_final]

        # 4. 构建上下文
        context_parts: list[str] = []
        for i, doc in enumerate(top_docs, 1):
            context_parts.append(
                f"[参考{i}] 来源: {doc['title']} ({doc['source']})\n{doc['content']}"
            )
        context = "\n\n".join(context_parts)

        # 5. LLM 生成
        prompt = RAG_GENERATION_PROMPT.format(context=context, query=question)
        response = await self.llm.ainvoke([HumanMessage(content=prompt)])
        answer = response.content if hasattr(response, "content") else str(response)

        return answer, top_docs

    async def query_with_stream(
        self,
        question: str,
        category: str | None = None,
    ):
        """
        流式 RAG 问答

        Yields: {"type": "sources", "data": [...]}
                {"type": "token", "data": "..."}
                {"type": "done"}
        """
        # 1. 查询改写
        search_query = question
        if self.enable_rewrite:
            search_query = await rewrite_query(question)

        # 2. 向量检索
        filter_expr = f'category == "{category}"' if category else None
        docs = await self.embedder.search(
            query=search_query,
            top_k=self.top_k_retrieval,
            filter_expr=filter_expr,
        )

        # 3. 重排序
        if self.enable_rerank and docs:
            top_docs = await rerank(question, docs, self.top_k_final)
        elif docs:
            docs.sort(key=lambda d: d.get("score", 0), reverse=True)
            top_docs = docs[: self.top_k_final]
        else:
            top_docs = []

        yield {"type": "sources", "data": top_docs}

        # 4. 构建上下文
        if not top_docs:
            yield {"type": "token", "data": "知识库中暂未找到相关信息。"}
            yield {"type": "done"}
            return

        context_parts: list[str] = []
        for i, doc in enumerate(top_docs, 1):
            context_parts.append(
                f"[参考{i}] 来源: {doc['title']} ({doc['source']})\n{doc['content']}"
            )
        context = "\n\n".join(context_parts)

        # 5. 流式生成
        prompt = RAG_GENERATION_PROMPT.format(context=context, query=question)
        async for chunk in self.llm.astream([HumanMessage(content=prompt)]):
            if chunk.content:
                yield {"type": "token", "data": chunk.content}

        yield {"type": "done"}
