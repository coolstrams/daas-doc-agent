"""知识库相关 Pydantic 模型"""

from datetime import datetime
from pydantic import BaseModel, Field


class KnowledgeDocument(BaseModel):
    """入库文档的元数据模型"""
    doc_id: str = Field(description="文档唯一标识")
    title: str = Field(description="文档标题")
    source_path: str = Field(description="源文件路径")
    file_type: str = Field(description="文件类型: pdf / docx / txt / md")
    category: str = Field(default="", description="分类: HR / 财务 / 技术...")
    chunk_count: int = Field(default=0, description="分块数量")
    uploaded_at: datetime = Field(default_factory=datetime.now)
    status: str = Field(default="active", description="active / deprecated")


class RAGQueryRequest(BaseModel):
    """RAG 查询请求"""
    question: str = Field(description="用户问题")
    category: str | None = Field(default=None, description="限定分类")
    top_k: int = Field(default=5, ge=1, le=50, description="返回文档数")


class RAGQueryResponse(BaseModel):
    """RAG 查询响应"""
    answer: str = Field(description="生成的回答")
    sources: list[dict] = Field(default_factory=list, description="引用的知识片段")
    latency_ms: float = Field(default=0.0, description="检索耗时 (毫秒)")


class BuildProgress(BaseModel):
    """知识库构建进度"""
    total_files: int = 0
    processed: int = 0
    total_chunks: int = 0
    inserted: int = 0
    errors: list[str] = Field(default_factory=list)
    elapsed_seconds: float = 0.0
