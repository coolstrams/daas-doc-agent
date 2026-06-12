"""文档加载器 — 支持 pdf / docx / txt / md 格式"""

import os
import uuid
import time
from pathlib import Path
from typing import Callable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── 懒加载各格式 loader (避免无依赖时崩溃) ─────────────────

LOADER_REGISTRY: dict[str, Callable] = {}


def _register_txt():
    from langchain_community.document_loaders import TextLoader

    def load(path: str) -> list[Document]:
        return TextLoader(path, encoding="utf-8").load()

    LOADER_REGISTRY[".txt"] = load


def _register_pdf():
    try:
        from langchain_community.document_loaders import PyPDFLoader

        def load(path: str) -> list[Document]:
            return PyPDFLoader(path).load()

        LOADER_REGISTRY[".pdf"] = load
    except ImportError:
        pass  # pypdf 未安装


def _register_docx():
    try:
        from langchain_community.document_loaders import Docx2txtLoader

        def load(path: str) -> list[Document]:
            return Docx2txtLoader(path).load()

        LOADER_REGISTRY[".docx"] = load
    except ImportError:
        pass  # docx2txt 未安装


def _register_md():
    try:
        from langchain_community.document_loaders import UnstructuredMarkdownLoader

        def load(path: str) -> list[Document]:
            return UnstructuredMarkdownLoader(path).load()

        LOADER_REGISTRY[".md"] = load
    except ImportError:
        pass  # unstructured 未安装


# 注册内置格式
_register_txt()
_register_pdf()
_register_docx()
_register_md()


# ── 扩展入口 ────────────────────────────────────────────────

def register_loader(ext: str, loader: Callable[[str], list[Document]]):
    """注册自定义格式加载器"""
    LOADER_REGISTRY[ext.lower()] = loader


# ── Document Loader ─────────────────────────────────────────

class DocumentLoader:
    """从文件或目录加载文档，自动分块"""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "；", ".", " ", ""],
        )

    def load_file(self, file_path: str, category: str = "") -> list[Document]:
        """加载单个文件并分块"""
        path = Path(file_path)
        ext = path.suffix.lower()

        loader = LOADER_REGISTRY.get(ext)
        if loader is None:
            raise ValueError(f"不支持的文件格式: {ext} (已注册: {list(LOADER_REGISTRY.keys())})")

        docs = loader(str(path))

        # 注入元数据
        title = path.stem
        source = str(path)
        for doc in docs:
            doc.metadata.setdefault("source", source)
            doc.metadata.setdefault("title", title)
            doc.metadata.setdefault("category", category)

        # 分块
        chunks = self.splitter.split_documents(docs)

        # 注入分块编号 + 唯一 ID
        now = int(time.time())
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["created_at"] = now
            chunk.metadata["chunk_id"] = f"{uuid.uuid4().hex[:16]}"

        return chunks

    def load_directory(
        self,
        dir_path: str,
        category: str | None = None,
        recursive: bool = True,
    ) -> list[Document]:
        """加载目录下所有支持的文档

        目录结构示例:
            企业知识库文档/
            ├── HR/
            │   ├── 考勤制度.pdf
            │   └── 招聘流程.docx
            └── 财务/
                └── 报销规范.md

        如果 category 为 None，则按子目录名自动分类。
        """
        path = Path(dir_path)
        if not path.is_dir():
            raise NotADirectoryError(f"不是目录: {dir_path}")

        all_chunks: list[Document] = []
        supported_exts = tuple(LOADER_REGISTRY.keys())

        pattern = "**/*" if recursive else "*"
        for file_path in path.glob(pattern):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in supported_exts:
                continue

            # 自动分类: 取文件相对于 dir_path 的第一级子目录
            if category is None:
                relative = file_path.relative_to(path)
                parts = relative.parts
                cat = parts[0] if len(parts) > 1 else ""
            else:
                cat = category

            try:
                chunks = self.load_file(str(file_path), category=cat)
                all_chunks.extend(chunks)
            except Exception as e:
                print(f"[WARN] 加载失败: {file_path} — {e}")

        return all_chunks

    @property
    def supported_formats(self) -> list[str]:
        return list(LOADER_REGISTRY.keys())
