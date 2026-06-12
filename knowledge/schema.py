"""Milvus Collection Schema 定义 — 兼容 MilvusClient API"""

from pymilvus import DataType
from core.config import config


# ── 字段定义 ────────────────────────────────────────────────

def build_schema(client, embedding_dim: int | None = None):
    """用 MilvusClient.create_schema() 构建 Schema"""
    dim = embedding_dim or config.EMBEDDING_DIM
    schema = client.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
        description="企业知识库 — 文档片段向量索引",
    )
    schema.add_field("id", DataType.VARCHAR, max_length=64, is_primary=True)
    schema.add_field("content", DataType.VARCHAR, max_length=65535)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=dim)
    schema.add_field("source", DataType.VARCHAR, max_length=512)
    schema.add_field("title", DataType.VARCHAR, max_length=256)
    schema.add_field("chunk_index", DataType.INT64)
    schema.add_field("category", DataType.VARCHAR, max_length=128)
    schema.add_field("created_at", DataType.INT64)
    return schema


# ── 索引参数 (pymilvus 3.0 IndexParams API) ─────────────────

INDEX_FIELD = "embedding"
INDEX_TYPE = "IVF_FLAT"
INDEX_METRIC = "COSINE"
INDEX_EXTRA_PARAMS = {"nlist": 1024}


# ── 搜索参数 ────────────────────────────────────────────────

SEARCH_PARAMS = {
    "metric_type": "COSINE",
    "params": {"nprobe": 16},
}

# 搜索输出字段
OUTPUT_FIELDS = ["id", "content", "source", "title", "category", "chunk_index"]


# ── 意图匹配库 Schema ───────────────────────────────────────

def build_intent_schema(client, embedding_dim: int | None = None):
    """构建意图匹配库的 Schema"""
    dim = embedding_dim or config.EMBEDDING_DIM
    schema = client.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
        description="意图匹配库 — 问题-意图关系对",
    )
    schema.add_field("id", DataType.VARCHAR, max_length=64, is_primary=True)
    schema.add_field("question", DataType.VARCHAR, max_length=1024)
    schema.add_field("question_embedding", DataType.FLOAT_VECTOR, dim=dim)
    schema.add_field("intent_type", DataType.VARCHAR, max_length=32)
    schema.add_field("confidence", DataType.FLOAT)
    schema.add_field("entities_json", DataType.VARCHAR, max_length=2048)
    schema.add_field("target_tool", DataType.VARCHAR, max_length=64)
    schema.add_field("target_params_json", DataType.VARCHAR, max_length=2048)
    schema.add_field("created_at", DataType.INT64)
    return schema


INTENT_COLLECTION = "intent_examples"
INTENT_INDEX_FIELD = "question_embedding"
INTENT_OUTPUT_FIELDS = [
    "id", "question", "intent_type", "confidence",
    "entities_json", "target_tool", "target_params_json", "created_at",
]
