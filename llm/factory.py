"""LLM 工厂 — 统一创建 ChatModel + Embedding 实例

自动适配 OpenAI 和 DashScope (通义千问):
- Chat:     DashScope compatible-mode 完全兼容 ChatOpenAI
- Embedding: DashScope compatible-mode 的 embeddings 格式有差异，
             自动切换到 DashScopeEmbeddings 原生实现
"""

import os

from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from core.config import config


# ── Chat Model ──────────────────────────────────────────────

def create_chat_model(
    model: str | None = None,
    temperature: float | None = None,
    streaming: bool = True,
) -> BaseChatModel:
    """创建 ChatModel 实例 (OpenAI / DashScope 兼容)"""

    return ChatOpenAI(
        model=model or config.LLM_MODEL,
        temperature=temperature if temperature is not None else config.LLM_TEMPERATURE,
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL,
        streaming=streaming,
    )


def create_intent_model() -> BaseChatModel:
    """意图识别专用 — temperature 极低以保证结构化输出稳定"""
    return create_chat_model(temperature=0.0, streaming=False)


# ── Embedding Model ─────────────────────────────────────────

def _is_dashscope() -> bool:
    """检测是否使用 DashScope 作为 embedding 后端"""
    base_url = config.OPENAI_BASE_URL or ""
    return "dashscope" in base_url or config.EMBEDDING_PROVIDER == "dashscope"


def create_embeddings(
    model: str | None = None,
    dimensions: int | None = None,
) -> Embeddings:
    """创建 Embedding 实例

    - OpenAI: 使用 OpenAIEmbeddings，dimensions 参数控制维度
    - DashScope: 使用 DashScopeEmbeddings (原生 API，compatible-mode 的
      embeddings 端点格式与 OpenAI 不完全兼容)
    """

    model_name = model or config.EMBEDDING_MODEL

    if _is_dashscope():
        return _create_dashscope_embeddings(model_name)

    return OpenAIEmbeddings(
        model=model_name,
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL,
        dimensions=dimensions or config.EMBEDDING_DIM,
    )


def _create_dashscope_embeddings(model_name: str) -> Embeddings:
    """创建 DashScope 原生 Embedding 实例

    text-embedding-v3: 1024 维
    text-embedding-v4: 支持 dim 参数指定维度
    """
    api_key = (
        config.OPENAI_API_KEY
        or os.getenv("DASHSCOPE_API_KEY", "")
    )

    try:
        from langchain_community.embeddings import DashScopeEmbeddings
        return DashScopeEmbeddings(
            model=model_name,
            dashscope_api_key=api_key,
        )
    except ImportError:
        raise ImportError(
            "DashScope Embeddings 需要 langchain-community，请运行:\n"
            "  pip install langchain-community"
        )


# ── Singletons ──────────────────────────────────────────────

_llm_singleton: BaseChatModel | None = None
_embedding_singleton: Embeddings | None = None


def get_llm() -> BaseChatModel:
    """获取全局单例 ChatModel"""
    global _llm_singleton
    if _llm_singleton is None:
        _llm_singleton = create_chat_model()
    return _llm_singleton


def get_embeddings() -> Embeddings:
    """获取全局单例 Embeddings"""
    global _embedding_singleton
    if _embedding_singleton is None:
        _embedding_singleton = create_embeddings()
    return _embedding_singleton


def reset_llm_singletons():
    """重置单例 (测试用)"""
    global _llm_singleton, _embedding_singleton
    _llm_singleton = None
    _embedding_singleton = None
