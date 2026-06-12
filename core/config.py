"""全局配置 — 从环境变量加载"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # LLM
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", os.getenv("DASHSCOPE_API_KEY", "sk-xxx"))
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))

    # Embedding
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
    EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "1024"))
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "openai")

    # Milvus
    MILVUS_URI: str = os.getenv("MILVUS_URI", "http://localhost:19530")
    MILVUS_COLLECTION: str = os.getenv("MILVUS_COLLECTION", "enterprise_knowledge")

    # Database (MySQL 8.0)
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "mysql+asyncmy://root:root@localhost:13306/agent"
    )

    # Service
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    DEBUG: bool = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes")
    API_KEY: str = os.getenv("API_KEY", "")  # 为空时跳过鉴权

    # Agent
    MAX_CLARIFICATION_ROUNDS: int = int(os.getenv("MAX_CLARIFICATION_ROUNDS", "2"))
    INTENT_CONFIDENCE_THRESHOLD: float = float(os.getenv("INTENT_CONFIDENCE_THRESHOLD", "0.7"))

    # 意图匹配库
    INTENT_COLLECTION: str = os.getenv("INTENT_COLLECTION", "intent_examples")
    INTENT_MATCH_THRESHOLD: float = float(os.getenv("INTENT_MATCH_THRESHOLD", "0.85"))

    # 知识库检索阈值 (比意图库低，文档语义匹配约 0.5-0.8)
    KB_MATCH_THRESHOLD: float = float(os.getenv("KB_MATCH_THRESHOLD", "0.65"))


config = Config()
