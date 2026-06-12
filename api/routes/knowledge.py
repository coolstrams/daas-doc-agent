"""知识库管理接口"""

import os
import tempfile
import uuid

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from pydantic import BaseModel, Field

from knowledge.embedder import EmbeddingPipeline

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


class UploadResponse(BaseModel):
    status: str
    file_name: str
    category: str
    chunks_inserted: int
    doc_id: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    category: str | None = None


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    category: str = Form(default=""),
):
    """上传企业文档到知识库

    支持格式: pdf, docx, txt, md
    文件自动分块、嵌入、存入 Milvus。
    """
    # 校验格式
    ext = os.path.splitext(file.filename or "")[1].lower()
    allowed = {".pdf", ".docx", ".txt", ".md"}
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: {ext}，支持: {', '.join(allowed)}",
        )

    # 校验文件大小 (最大 50MB)
    MAX_UPLOAD_SIZE = 50 * 1024 * 1024
    if file.size is not None and file.size > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"文件大小超出限制 (最大 50MB)",
        )

    # 写入临时文件
    suffix = ext if ext else ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        from knowledge.loader import DocumentLoader

        loader = DocumentLoader()
        chunks = loader.load_file(tmp_path, category=category)

        if not chunks:
            raise HTTPException(status_code=400, detail="文档内容为空，无法提取文本")

        pipeline = EmbeddingPipeline()
        inserted = await pipeline.embed_and_store(chunks)

        doc_id = uuid.uuid4().hex[:16]

        return UploadResponse(
            status="ok",
            file_name=file.filename or "unknown",
            category=category,
            chunks_inserted=inserted,
            doc_id=doc_id,
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        os.unlink(tmp_path)


@router.post("/search")
async def search_knowledge(req: SearchRequest):
    """直接搜索知识库 (不经过 LLM 生成)"""
    pipeline = EmbeddingPipeline()
    filter_expr = f'category == "{req.category}"' if req.category else None
    docs = await pipeline.search(
        query=req.query,
        top_k=req.top_k,
        filter_expr=filter_expr,
    )
    return {"query": req.query, "results": docs, "count": len(docs)}


@router.get("/stats")
async def knowledge_stats():
    """知识库统计"""
    pipeline = EmbeddingPipeline()
    return {"total_chunks": pipeline.count()}
