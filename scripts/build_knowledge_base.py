"""批量构建知识库

将指定目录下的文档加载、分块、嵌入、存入 Milvus。

用法:
    python scripts/build_knowledge_base.py --dir 企业知识库文档/
    python scripts/build_knowledge_base.py --dir 企业知识库文档/ --category HR
    python scripts/build_knowledge_base.py --dir 企业知识库文档/ --batch-size 30 --chunk-size 300
    python scripts/build_knowledge_base.py --file 企业知识库文档/HR/考勤制度.pdf
"""

import argparse
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge.loader import DocumentLoader
from knowledge.embedder import EmbeddingPipeline


async def build_from_directory(
    dir_path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    batch_size: int = 50,
    category: str | None = None,
):
    """从目录批量构建知识库"""
    print(f"[*] 开始加载目录: {dir_path}")
    t0 = time.time()

    # 加载 + 分块
    loader = DocumentLoader(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = loader.load_directory(dir_path, category=category)

    if not chunks:
        print("[!] 未找到支持的文档文件")
        return

    print(f"[OK] 加载完成: {len(chunks)} 个文本块 (支持格式: {loader.supported_formats})")

    # 嵌入 + 入库
    pipeline = EmbeddingPipeline()
    total = await pipeline.embed_and_store(chunks, batch_size=batch_size)

    elapsed = time.time() - t0
    print(f"[OK] 入库完成: {total} / {len(chunks)} 条, 耗时 {elapsed:.1f}s")


async def build_from_file(
    file_path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    batch_size: int = 50,
    category: str = "",
):
    """从单个文件构建"""
    print(f"[*] 加载文件: {file_path}")
    t0 = time.time()

    loader = DocumentLoader(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = loader.load_file(file_path, category=category)

    print(f"[OK] 分块完成: {len(chunks)} 个文本块")

    pipeline = EmbeddingPipeline()
    total = await pipeline.embed_and_store(chunks, batch_size=batch_size)

    elapsed = time.time() - t0
    print(f"[OK] 入库完成: {total} / {len(chunks)} 条, 耗时 {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="批量构建知识库")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dir", type=str, help="加载整个目录")
    group.add_argument("--file", type=str, help="加载单个文件")

    parser.add_argument("--category", type=str, default=None, help="分类标签")
    parser.add_argument("--chunk-size", type=int, default=500, help="分块大小 (字符数)")
    parser.add_argument("--chunk-overlap", type=int, default=50, help="分块重叠")
    parser.add_argument("--batch-size", type=int, default=50, help="嵌入批次大小")
    args = parser.parse_args()

    if args.dir:
        asyncio.run(build_from_directory(
            dir_path=args.dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            batch_size=args.batch_size,
            category=args.category,
        ))
    else:
        asyncio.run(build_from_file(
            file_path=args.file,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            batch_size=args.batch_size,
            category=args.category or "",
        ))


if __name__ == "__main__":
    main()
