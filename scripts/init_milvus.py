"""初始化 Milvus Collection — MilvusClient API

用法:
    python scripts/init_milvus.py              # 创建 (已存在则检查/补建索引)
    python scripts/init_milvus.py --force      # 删除重建
    python scripts/init_milvus.py --reindex    # 仅重建索引 (不删除数据)
    python scripts/init_milvus.py --dry-run    # 只打印 schema，不操作
    python scripts/init_milvus.py --info       # 显示 Collection 状态
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pymilvus import MilvusClient
from pymilvus.milvus_client.index import IndexParams
from knowledge.schema import (
    build_schema,
    INDEX_FIELD,
    INDEX_TYPE,
    INDEX_METRIC,
    INDEX_EXTRA_PARAMS,
)
from core.config import config


def get_client(uri: str | None = None) -> MilvusClient:
    target = uri or config.MILVUS_URI
    return MilvusClient(uri=target)


def _has_index(client: MilvusClient, collection_name: str) -> bool:
    """检查 Collection 是否有索引"""
    try:
        state = client.describe_index(collection_name=collection_name, index_name=INDEX_FIELD)
        return bool(state)
    except Exception:
        return False


def _create_index(client: MilvusClient, collection_name: str) -> bool:
    """创建索引，返回是否成功"""
    try:
        index_params = IndexParams()
        index_params.add_index(
            field_name=INDEX_FIELD,
            index_type=INDEX_TYPE,
            metric_type=INDEX_METRIC,
            **INDEX_EXTRA_PARAMS,
        )
        client.create_index(
            collection_name=collection_name,
            index_params=index_params,
        )
        print(f"[OK] 已创建索引: {INDEX_TYPE} on [{INDEX_FIELD}]")
        return True
    except Exception as e:
        print(f"[!] 索引创建失败: {e}")
        return False


def _load_collection(client: MilvusClient, collection_name: str):
    """加载 Collection 到内存"""
    try:
        client.load_collection(collection_name=collection_name)
        print(f"[OK] Collection [{collection_name}] 已加载到内存")
    except Exception as e:
        print(f"[!] 加载失败: {e}")
        raise


def init_collection(uri: str | None = None, force: bool = False, reindex: bool = False):
    """创建 Collection 和索引"""
    client = get_client(uri)
    collection_name = config.MILVUS_COLLECTION

    # ── 已存在 ──
    if client.has_collection(collection_name):
        if force:
            print(f"[!] 删除已有 Collection: {collection_name}")
            client.drop_collection(collection_name)
        elif reindex:
            print(f"[!] 重建索引 (保留数据)...")
            try:
                client.release_collection(collection_name)
            except Exception:
                pass
            try:
                client.drop_index(collection_name=collection_name, index_name=INDEX_FIELD)
            except Exception:
                pass
            if _create_index(client, collection_name):
                _load_collection(client, collection_name)
            return
        elif _has_index(client, collection_name):
            _load_collection(client, collection_name)
            return
        else:
            print(f"[WARN] Collection [{collection_name}] 存在但缺少索引，补建...")
            if _create_index(client, collection_name):
                _load_collection(client, collection_name)
            else:
                print(f"[!] 补建索引失败，请用 --force 删除重建")
                sys.exit(1)
            return

    # ── 新建 ──
    schema = build_schema(client)
    client.create_collection(collection_name=collection_name, schema=schema)
    print(f"[OK] 已创建 Collection: {collection_name}")

    if not _create_index(client, collection_name):
        print(f"[!] 索引创建失败，请检查 Milvus 配置")
        sys.exit(1)

    _load_collection(client, collection_name)


def show_info(uri: str | None = None):
    """显示 Collection 信息"""
    client = get_client(uri)
    collection_name = config.MILVUS_COLLECTION

    if not client.has_collection(collection_name):
        print(f"[!] Collection [{collection_name}] 不存在")
        return

    stats = client.get_collection_stats(collection_name=collection_name)
    print(f"Collection: {collection_name}")
    print(f"  实体数: {stats.get('row_count', 0)}")
    print(f"  索引: ", end="")
    try:
        idx_info = client.describe_index(collection_name=collection_name, index_name=INDEX_FIELD)
        print(f"{idx_info.get('index_type', '?')} on [{INDEX_FIELD}]")
    except Exception:
        print("(无)")


def main():
    parser = argparse.ArgumentParser(description="初始化 Milvus 知识库")
    parser.add_argument("--force", action="store_true", help="强制删除并重建")
    parser.add_argument("--reindex", action="store_true", help="仅重建索引 (保留数据)")
    parser.add_argument("--dry-run", action="store_true", help="仅打印 schema，不实际操作")
    parser.add_argument("--info", action="store_true", help="显示当前 Collection 信息")
    parser.add_argument("--uri", type=str, default=None, help="Milvus 连接 URI")
    args = parser.parse_args()

    if args.dry_run:
        print(f"=== Dry Run ===")
        print(f"Index: {INDEX_TYPE}, Metric: {INDEX_METRIC}")
        print(f"Fields: id, content, embedding(FLOAT_VECTOR), source, title, chunk_index, category, created_at")
        return

    if args.info:
        print(f"[OK] 已连接 Milvus: {args.uri or config.MILVUS_URI}")
        show_info(args.uri)
        return

    print(f"[OK] 已连接 Milvus: {args.uri or config.MILVUS_URI}")
    init_collection(uri=args.uri, force=args.force, reindex=args.reindex)
    show_info(args.uri)
    print("\n=== 初始化完成 ===")


if __name__ == "__main__":
    main()
