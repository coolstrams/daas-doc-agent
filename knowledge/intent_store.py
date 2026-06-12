"""意图匹配库 — 问题-意图关系对的 CRUD + 向量检索"""

import asyncio
import json
import logging
import time
import uuid

from pymilvus import MilvusClient
from pymilvus.milvus_client.index import IndexParams

from core.config import config
from knowledge.embedder import get_client
from knowledge.schema import (
    INTENT_COLLECTION,
    INTENT_INDEX_FIELD,
    INTENT_OUTPUT_FIELDS,
    SEARCH_PARAMS,
)
from llm.factory import get_embeddings

logger = logging.getLogger(__name__)


class IntentStore:
    """意图匹配库 — 存 (question, intent) 关系对"""

    def __init__(self, collection_name: str | None = None):
        self.collection_name = collection_name or config.INTENT_COLLECTION
        self._client = get_client()
        self._embeddings = get_embeddings()

    # ── 初始化 ─────────────────────────────────────────────

    def ensure_collection(self):
        """确保 collection 存在并已加载"""
        from knowledge.schema import (
            build_intent_schema,
            INDEX_TYPE,
            INDEX_METRIC,
            INDEX_EXTRA_PARAMS,
        )

        if self._client.has_collection(self.collection_name):
            if not self._has_index():
                self._create_index(INDEX_TYPE, INDEX_METRIC, INDEX_EXTRA_PARAMS)
            try:
                self._client.load_collection(collection_name=self.collection_name)
            except Exception:
                pass
            return

        schema = build_intent_schema(self._client)
        self._client.create_collection(collection_name=self.collection_name, schema=schema)
        self._create_index(INDEX_TYPE, INDEX_METRIC, INDEX_EXTRA_PARAMS)
        self._client.load_collection(collection_name=self.collection_name)
        logger.info(f"[IntentStore] 已创建集合: {self.collection_name}")

    def _has_index(self) -> bool:
        try:
            self._client.describe_index(
                collection_name=self.collection_name,
                index_name=INTENT_INDEX_FIELD,
            )
            return True
        except Exception:
            return False

    def _create_index(self, index_type: str, metric: str, extra_params: dict):
        index_params = IndexParams()
        index_params.add_index(
            field_name=INTENT_INDEX_FIELD,
            index_type=index_type,
            metric_type=metric,
            **extra_params,
        )
        self._client.create_index(
            collection_name=self.collection_name,
            index_params=index_params,
        )

    # ── 添加 ───────────────────────────────────────────────

    async def add(
        self,
        question: str,
        intent_type: str,
        entities: dict | None = None,
        target_tool: str = "",
        target_params: dict | None = None,
        confidence: float = 0.95,
    ) -> str:
        """嵌入问题并存入意图库，返回 id"""
        self.ensure_collection()

        vec = await self._embeddings.aembed_query(question)
        intent_id = uuid.uuid4().hex[:16]
        now = int(time.time())

        row = {
            "id": intent_id,
            "question": question,
            "question_embedding": vec,
            "intent_type": intent_type,
            "confidence": confidence,
            "entities_json": json.dumps(entities or {}, ensure_ascii=False),
            "target_tool": target_tool or "",
            "target_params_json": json.dumps(target_params or {}, ensure_ascii=False),
            "created_at": now,
        }

        await asyncio.to_thread(
            self._client.insert, collection_name=self.collection_name, data=[row]
        )
        logger.info(f"[IntentStore] 已添加: {question[:40]}... → {intent_type}")
        return intent_id

    # ── 搜索 ───────────────────────────────────────────────

    async def search(self, question: str, top_k: int = 5) -> list[dict]:
        """搜索最相似的问题-意图对，返回带 similarity 的列表"""
        self.ensure_collection()

        try:
            vec = await self._embeddings.aembed_query(question)
        except Exception:
            logger.exception("意图匹配 embedding 失败")
            return []

        results = await asyncio.to_thread(
            self._client.search,
            collection_name=self.collection_name,
            data=[vec],
            anns_field=INTENT_INDEX_FIELD,
            limit=top_k,
            output_fields=INTENT_OUTPUT_FIELDS,
            search_params=SEARCH_PARAMS,
        )

        items: list[dict] = []
        for hits in results:
            for hit in hits:
                entity = hit.get("entity", {})
                items.append({
                    "id": hit.get("id", ""),
                    "question": entity.get("question", ""),
                    "intent_type": entity.get("intent_type", "chitchat"),
                    "confidence": entity.get("confidence", 0.0),
                    "entities": json.loads(entity.get("entities_json", "{}") or "{}"),
                    "target_tool": entity.get("target_tool", ""),
                    "target_params": json.loads(entity.get("target_params_json", "{}") or "{}"),
                    "similarity": hit.get("distance", 0),
                })

        items.sort(key=lambda x: x["similarity"], reverse=True)
        return items

    # ── 管理 ───────────────────────────────────────────────

    def list_all(self, limit: int = 50, offset: int = 0) -> list[dict]:
        """列出所有意图对（用于管理）"""
        try:
            results = self._client.query(
                collection_name=self.collection_name,
                filter="id != ''",
                output_fields=INTENT_OUTPUT_FIELDS,
                limit=limit,
                offset=offset,
            )
            for item in results:
                item["entities"] = json.loads(item.get("entities_json", "{}") or "{}")
                item["target_params"] = json.loads(item.get("target_params_json", "{}") or "{}")
            return results
        except Exception:
            return []

    def delete(self, intent_id: str) -> bool:
        """删除指定意图对"""
        try:
            self._client.delete(
                collection_name=self.collection_name,
                filter=f'id == "{intent_id}"',
            )
            return True
        except Exception as e:
            logger.error(f"删除意图失败: {e}")
            return False

    def drop(self):
        """删除整个意图库"""
        if self._client.has_collection(self.collection_name):
            self._client.drop_collection(self.collection_name)
            logger.warning(f"[IntentStore] 已删除集合: {self.collection_name}")

    def count(self) -> int:
        """意图对总数"""
        try:
            stats = self._client.get_collection_stats(
                collection_name=self.collection_name
            )
            return stats.get("row_count", 0)
        except Exception:
            return 0

    async def import_batch(self, pairs: list[dict]) -> int:
        """批量导入意图对，返回成功条数"""
        self.ensure_collection()

        questions = [p["question"] for p in pairs]
        try:
            vectors = await self._embeddings.aembed_documents(questions)
        except Exception:
            logger.exception("批量 embedding 失败")
            return 0

        now = int(time.time())
        rows = []
        for i, p in enumerate(pairs):
            rows.append({
                "id": p.get("id", uuid.uuid4().hex[:16]),
                "question": p["question"],
                "question_embedding": vectors[i],
                "intent_type": p.get("intent_type", "qa"),
                "confidence": p.get("confidence", 0.95),
                "entities_json": json.dumps(p.get("entities", {}), ensure_ascii=False),
                "target_tool": p.get("target_tool", ""),
                "target_params_json": json.dumps(p.get("target_params", {}), ensure_ascii=False),
                "created_at": now,
            })

        await asyncio.to_thread(
            self._client.insert, collection_name=self.collection_name, data=rows
        )
        logger.info(f"[IntentStore] 批量导入 {len(rows)} 条意图对")
        return len(rows)


# 全局单例
_intent_store: IntentStore | None = None


def get_intent_store() -> IntentStore:
    global _intent_store
    if _intent_store is None:
        _intent_store = IntentStore()
    return _intent_store
