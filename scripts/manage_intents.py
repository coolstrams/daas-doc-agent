"""意图匹配库维护脚本

用法:
    # 初始化 collection
    python scripts/manage_intents.py init

    # 添加单条
    python scripts/manage_intents.py add \
        --question "休假流程怎么提" \
        --intent qa \
        --keywords "休假,流程" \
        --topic "休假流程"

    python scripts/manage_intents.py add \
        --question "帮我发邮件给张三" \
        --intent action \
        --tool send_email \
        --params '{"to":"zhangsan@example.com","subject":"测试"}'

    # 批量导入 (JSON 文件)
    python scripts/manage_intents.py import --file intents.json

    # 列表
    python scripts/manage_intents.py list
    python scripts/manage_intents.py list --limit 20 --offset 10

    # 搜索测试
    python scripts/manage_intents.py search --query "休假怎么申请"

    # 删除
    python scripts/manage_intents.py delete --id abc123

    # 统计
    python scripts/manage_intents.py stats

    # 重建
    python scripts/manage_intents.py reset

JSON 导入格式 (intents.json):
[
    {
        "question": "柜员周一到周五休假怎么提流程",
        "intent_type": "qa",
        "entities": {"keywords": ["柜员", "休假", "流程"], "topic": "柜员休假流程"},
        "confidence": 0.95
    },
    {
        "question": "帮我发邮件给张三",
        "intent_type": "action",
        "target_tool": "send_email",
        "target_params": {"to": "zhangsan@example.com"},
        "confidence": 0.9
    }
]
"""

import argparse
import asyncio
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knowledge.intent_store import IntentStore
from core.config import config


def _ensure_utf8():
    """Windows 下强制 utf-8 输出"""
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


async def cmd_init(args):
    store = IntentStore()
    store.ensure_collection()
    print(f"[OK] 意图匹配库已就绪: {store.collection_name}")


async def cmd_add(args):
    store = IntentStore()

    entities = {}
    if args.keywords:
        entities["keywords"] = [k.strip() for k in args.keywords.split(",")]
    if args.topic:
        entities["topic"] = args.topic
    if args.category:
        entities["category"] = args.category

    target_params = None
    if args.params:
        target_params = json.loads(args.params)

    intent_id = await store.add(
        question=args.question,
        intent_type=args.intent,
        entities=entities,
        target_tool=args.tool or "",
        target_params=target_params,
        confidence=args.confidence,
    )
    print(f"[OK] 已添加意图对:")
    print(f"  id: {intent_id}")
    print(f"  question: {args.question}")
    print(f"  intent_type: {args.intent}")
    if entities:
        print(f"  entities: {json.dumps(entities, ensure_ascii=False)}")
    if args.tool:
        print(f"  target_tool: {args.tool}")
        print(f"  target_params: {args.params}")


async def cmd_import(args):
    filepath = args.file
    if not os.path.exists(filepath):
        print(f"[!] 文件不存在: {filepath}")
        sys.exit(1)

    with open(filepath, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    if not isinstance(pairs, list):
        print("[!] JSON 文件应包含数组")
        sys.exit(1)

    store = IntentStore()
    count = await store.import_batch(pairs)
    print(f"[OK] 批量导入完成: {count}/{len(pairs)} 条")


def cmd_list(args):
    store = IntentStore()
    items = store.list_all(limit=args.limit, offset=args.offset)

    if not items:
        print("(暂无意图对)")
        return

    print(f"共 {store.count()} 条, 当前显示 {len(items)} 条:\n")
    print(f"{'ID':<18} {'意图':<10} {'相似度':>6}  问题")
    print("-" * 90)
    for item in items:
        q = item.get("question", "")[:50]
        print(f"{item.get('id',''):<18} {item.get('intent_type',''):<10} {item.get('confidence',0):>6.2f}  {q}")


async def cmd_search(args):
    store = IntentStore()
    results = await store.search(args.query, top_k=10)

    if not results:
        print("(未找到匹配的意图对)")
        return

    print(f"查询: {args.query}\n")
    for i, r in enumerate(results):
        marker = ">>>" if r["similarity"] >= config.INTENT_MATCH_THRESHOLD else "   "
        print(f"{marker} [{i+1}] similarity={r['similarity']:.4f} | {r['intent_type']}")
        print(f"    question: {r['question'][:100]}")
        if r.get("entities"):
            print(f"    entities: {json.dumps(r['entities'], ensure_ascii=False)}")
        if r.get("target_tool"):
            print(f"    tool: {r['target_tool']}")
        print()


def cmd_delete(args):
    store = IntentStore()
    ok = store.delete(args.id)
    if ok:
        print(f"[OK] 已删除: {args.id}")
    else:
        print(f"[!] 删除失败: {args.id}")


def cmd_stats(args):
    store = IntentStore()
    if not store._client.has_collection(store.collection_name):
        print(f"[!] 意图匹配库 [{store.collection_name}] 未初始化")
        print(f"  请先运行: python scripts/manage_intents.py init")
        return
    count = store.count()
    print(f"意图匹配库: {store.collection_name}")
    print(f"  问题-意图对: {count} 条")
    print(f"  命中阈值: {config.INTENT_MATCH_THRESHOLD}")


async def cmd_reset(args):
    confirm = input("确认删除整个意图匹配库? [y/N]: ")
    if confirm.lower() != "y":
        print("已取消")
        return

    store = IntentStore()
    store.drop()
    await cmd_init(args)


async def cmd_generate_qa(args):
    """从知识库文档自动生成 QA 意图对"""
    from pymilvus import MilvusClient
    from langchain_core.messages import HumanMessage
    from llm.factory import get_llm

    client = MilvusClient(uri=config.MILVUS_URI)
    kb_col = config.MILVUS_COLLECTION

    if not client.has_collection(kb_col):
        print(f"[!] 知识库 Collection [{kb_col}] 不存在")
        return

    # 提取所有不重复的文档
    try:
        results = client.query(
            collection_name=kb_col,
            filter="id != ''",
            output_fields=["id", "title", "source", "category", "content"],
            limit=args.max_docs or 100,
        )
    except Exception as e:
        print(f"[!] 查询知识库失败: {e}")
        return

    # 按 source 去重，取每个文档的第一段内容作为代表
    seen_sources = {}
    for r in results:
        src = r.get("source", "")
        if src and src not in seen_sources:
            seen_sources[src] = {
                "title": r.get("title", ""),
                "source": src,
                "category": r.get("category", ""),
                "content": (r.get("content", "") or "")[:500],
            }

    if not seen_sources:
        print("[!] 知识库中没有文档")
        return

    docs = list(seen_sources.values())
    print(f"知识库共 {len(results)} 个片段, 去重后 {len(docs)} 份文档")

    if args.dry_run:
        print("\n[DRY RUN] 将处理以下文档:")
        for i, doc in enumerate(docs, 1):
            print(f"  {i}. {doc['title'][:60]} ({doc['source'][:60]})")
        return

    # 用 LLM 为每份文档生成问题
    llm = get_llm()
    store = IntentStore()
    total_added = 0

    for i, doc in enumerate(docs):
        prompt = f"""根据以下文档内容，生成 {args.per_doc} 个用户可能会问的问题。

文档标题: {doc['title']}
文档来源: {doc['source']}
内容片段: {doc['content'][:400]}

要求:
- 问题是用户日常工作中会自然提出的
- 覆盖文档中的关键信息点
- 用中文提问
- 每行一个问题，不要编号

直接输出问题列表:"""

        try:
            resp = await llm.ainvoke([HumanMessage(content=prompt)])
            text = resp.content if hasattr(resp, "content") else str(resp)
        except Exception as e:
            print(f"  [!] LLM 调用失败 ({doc['title'][:30]}): {e}")
            continue

        questions = [q.strip().lstrip("-0123456789.、 ") for q in text.split("\n") if q.strip() and len(q.strip()) > 4]
        questions = questions[:args.per_doc]

        if not questions:
            continue

        # 批量添加
        pairs = []
        for q in questions:
            pairs.append({
                "question": q,
                "intent_type": "qa",
                "entities": {"category": doc.get("category", ""), "topic": doc.get("title", "")},
                "confidence": 0.9,
            })

        count = await store.import_batch(pairs)
        total_added += count
        print(f"  [{i}/{len(docs)}] {doc['title'][:40]:<40} → 生成 {count} 条")

    print(f"\n[OK] 共生成 {total_added} 条 QA 意图对")

    # 提示用户也添加 action 意图
    action_count = store.count() - total_added
    if action_count < 5:
        print(f"\n提示: 当前仅有少量 action 意图对。建议手动添加常用操作:")
        print(f"  python scripts/manage_intents.py add --question \"帮我查...\" --intent action --tool search_contact ...")
        print(f"  python scripts/manage_intents.py add --question \"帮我定会议室\" --intent action --tool book_meeting_room ...")


def main():
    _ensure_utf8()

    parser = argparse.ArgumentParser(description="意图匹配库维护工具")
    sub = parser.add_subparsers(dest="command")

    # init
    sub.add_parser("init", help="初始化 collection")

    # add
    p_add = sub.add_parser("add", help="添加单条意图对")
    p_add.add_argument("--question", required=True, help="问题文本")
    p_add.add_argument("--intent", required=True,
                       choices=["qa", "action", "chitchat", "unclear"],
                       help="意图类型")
    p_add.add_argument("--keywords", default="", help="关键词, 逗号分隔")
    p_add.add_argument("--topic", default="", help="主题")
    p_add.add_argument("--category", default="", help="分类")
    p_add.add_argument("--tool", default="", help="目标工具名")
    p_add.add_argument("--params", default="{}", help="工具参数 JSON")
    p_add.add_argument("--confidence", type=float, default=0.95, help="置信度")

    # import
    p_import = sub.add_parser("import", help="批量导入 JSON 文件")
    p_import.add_argument("--file", required=True, help="JSON 文件路径")

    # list
    p_list = sub.add_parser("list", help="列出所有意图对")
    p_list.add_argument("--limit", type=int, default=50)
    p_list.add_argument("--offset", type=int, default=0)

    # search
    p_search = sub.add_parser("search", help="测试检索")
    p_search.add_argument("--query", required=True, help="查询文本")

    # delete
    p_delete = sub.add_parser("delete", help="删除指定意图对")
    p_delete.add_argument("--id", required=True, help="意图对 ID")

    # stats
    sub.add_parser("stats", help="统计信息")

    # reset
    sub.add_parser("reset", help="删除重建")

    # generate-qa
    p_gen = sub.add_parser("generate-qa", help="从知识库文档自动生成 QA 意图")
    p_gen.add_argument("--per-doc", type=int, default=3, help="每份文档生成的问题数 (默认3)")
    p_gen.add_argument("--max-docs", type=int, default=50, help="最多处理的文档数")
    p_gen.add_argument("--dry-run", action="store_true", help="仅预览，不实际导入")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    cmd_func = f"cmd_{args.command.replace('-', '_')}"

    if args.command in ("init", "add", "import", "search", "reset", "generate-qa"):
        asyncio.run(globals()[cmd_func](args))
    else:
        globals()[cmd_func](args)


if __name__ == "__main__":
    main()
