"""Embedding 管道 — 嵌入 + Milvus CRUD (MilvusClient API)"""

import asyncio
import time
import uuid
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pymilvus import MilvusClient

from core.config import config
from knowledge.schema import SEARCH_PARAMS, OUTPUT_FIELDS
from llm.factory import get_embeddings


# ── Client ──────────────────────────────────────────────────

_client: MilvusClient | None = None


def get_client(uri: str | None = None) -> MilvusClient:
    """获取全局单例 MilvusClient"""
    global _client
    if _client is None:
        _client = MilvusClient(uri=uri or config.MILVUS_URI)
    return _client


def reset_client():
    """重置 client (测试用)"""
    global _client
    _client = None


# ── Embedding Pipeline ──────────────────────────────────────

class EmbeddingPipeline:
    """文档嵌入 + Milvus 入库 + 向量检索"""

    def __init__(
        self,
        embeddings: Embeddings | None = None,
        collection_name: str | None = None,
    ):
        self.embeddings = embeddings or get_embeddings()
        self.collection_name = collection_name or config.MILVUS_COLLECTION
        self._client = get_client()

    # ── 嵌入入库 ─────────────────────────────────────────

    async def embed_and_store(
        self,
        docs: list[Document],
        collection_name: str | None = None,
        batch_size: int = 50,
    ) -> int:
        """批量嵌入文档并存入 Milvus，返回成功入库条数"""
        col = collection_name or self.collection_name
        total = 0

        for i in range(0, len(docs), batch_size):
            batch = docs[i : i + batch_size]
            texts = [doc.page_content for doc in batch]
            vectors = await self.embeddings.aembed_documents(texts)

            now = int(time.time())
            rows: list[dict[str, Any]] = []
            for doc, vec in zip(batch, vectors):
                rows.append({
                    "id": doc.metadata.get("chunk_id", uuid.uuid4().hex[:16]),
                    "content": doc.page_content[:65535],
                    "embedding": vec,
                    "source": doc.metadata.get("source", "")[:512],
                    "title": doc.metadata.get("title", "")[:256],
                    "chunk_index": doc.metadata.get("chunk_index", 0),
                    "category": doc.metadata.get("category", "")[:128],
                    "created_at": doc.metadata.get("created_at", now),
                })

            await asyncio.to_thread(
                self._client.insert, collection_name=col, data=rows
            )
            total += len(rows)

        return total

    # ── 向量检索 ─────────────────────────────────────────

    async def search(
        self,
        query: str,
        top_k: int = 20,
        filter_expr: str | None = None,
        collection_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """向量检索"""
        col = collection_name or self.collection_name
        query_vec = await self.embeddings.aembed_query(query)

        results = await asyncio.to_thread(
            self._client.search,
            collection_name=col,
            data=[query_vec],
            anns_field="embedding",
            search_params=SEARCH_PARAMS,
            limit=top_k,
            filter=filter_expr or "",
            output_fields=OUTPUT_FIELDS,
        )

        docs: list[dict[str, Any]] = []
        for hits in results:
            for hit in hits:
                docs.append({
                    "id": hit.get("id", ""),
                    "score": float(hit.get("distance", 0)),
                    "content": hit.get("entity", {}).get("content", ""),
                    "source": hit.get("entity", {}).get("source", ""),
                    "title": hit.get("entity", {}).get("title", ""),
                    "category": hit.get("entity", {}).get("category", ""),
                    "chunk_index": hit.get("entity", {}).get("chunk_index", 0),
                })

        return docs

    # ── 删除 ─────────────────────────────────────────────

    def delete_by_source(self, source: str, collection_name: str | None = None):
        col = collection_name or self.collection_name
        self._client.delete(collection_name=col, filter=f'source == "{source}"')

    def delete_by_category(self, category: str, collection_name: str | None = None):
        col = collection_name or self.collection_name
        self._client.delete(collection_name=col, filter=f'category == "{category}"')

    def count(self, collection_name: str | None = None) -> int:
        col = collection_name or self.collection_name
        try:
            stats = self._client.get_collection_stats(collection_name=col)
            return stats.get("row_count", 0)
        except Exception:
            return 0
