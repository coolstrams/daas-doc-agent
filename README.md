# DaaS Doc Agent

通用对话 Agent — 意图匹配库 + 知识库 RAG + 工具调用 + 流式输出

> 详细设计见 [DESIGN.md](./DESIGN.md)，部署指南见 [DEPLOY.md](./DEPLOY.md)

## 架构概览

```
用户输入 → 三级意图管道 → 路由分发 → 流式输出 (SSE)

  ① intent_examples 库匹配 action 意图 (sim ≥ 0.85)
  ② enterprise_knowledge 检索 qa 意图   (score ≥ 0.65)
  ③ 都不匹配 → chitchat 兜底 (直接 LLM 对话)

  qa     → 知识库检索 → RAG 生成答案
  action → 参数补全   → 确认 → 工具执行
  chitchat → LLM 闲聊回复
```

## 快速开始

```bash
# 1. 安装依赖
poetry install

# 2. 启动基础设施 (MySQL + Milvus)
docker run -d --name agent-mysql -p 13306:3306 \
  -e MYSQL_ROOT_PASSWORD=root -e MYSQL_DATABASE=agent \
  -e MYSQL_CHARACTER_SET_SERVER=utf8mb4 \
  -e MYSQL_COLLATION_SERVER=utf8mb4_unicode_ci \
  mysql:8.0

# 3. 初始化 Milvus 知识库
python scripts/init_milvus.py

# 4. 初始化意图匹配库
python scripts/manage_intents.py init

# 5. 构建知识库 (可选)
python scripts/build_knowledge_base.py --dir 企业知识库文档/

# 6. 自动生成 QA 意图 (可选)
python scripts/manage_intents.py generate-qa --per-doc 3

# 7. 启动服务
uvicorn api.main:app --reload
```

## 脚本说明

| 脚本 | 作用 |
|------|------|
| `scripts/init_milvus.py` | 初始化 enterprise_knowledge Collection |
| `scripts/build_knowledge_base.py` | 文档入库 (支持 PDF/DOCX/TXT/MD) |
| `scripts/manage_intents.py` | 意图匹配库维护 (CRUD + 检索 + 自动生成) |

## 意图匹配库维护

`scripts/manage_intents.py` 管理「问题 → 意图」关系对。Agent 通过向量相似度匹配意图，命中直接使用，跳过 LLM 推断。

> **注意**: action 意图库中的参数仅为示例，实际执行时丢弃。用户需在对话中提供真实参数（多轮补全）。

### 初始化

```bash
python scripts/manage_intents.py init
```

### 添加意图

```bash
# QA 类
python scripts/manage_intents.py add \
    --question "柜员休假流程怎么提" \
    --intent qa \
    --keywords "柜员,休假,流程" \
    --topic "柜员休假流程"

# Action 类 (不填具体参数 — 由用户对话提供)
python scripts/manage_intents.py add \
    --question "帮我定个会议室" \
    --intent action \
    --tool book_meeting_room

# Action 类 (带确认 — 发邮件、定会议室)
python scripts/manage_intents.py add \
    --question "帮我查张三的电话" \
    --intent action \
    --tool search_contact

# Chitchat 类
python scripts/manage_intents.py add \
    --question "你好，你能做什么" \
    --intent chitchat
```

| 参数 | 说明 |
|------|------|
| `--question` | 问题文本 (必填) |
| `--intent` | 意图类型: `qa` / `action` / `chitchat` / `unclear` (必填) |
| `--keywords` | 关键词，逗号分隔 |
| `--topic` | 主题 |
| `--category` | 分类 |
| `--tool` | 目标工具名 (action 类填写) |
| `--params` | 工具参数 JSON (仅作为匹配参考) |
| `--confidence` | 置信度，默认 0.95 |

### 批量导入

```json
[
    {
        "question": "柜员周一到周五休假怎么提流程",
        "intent_type": "qa",
        "entities": {"keywords": ["柜员", "休假", "流程"], "topic": "柜员休假流程"},
        "confidence": 0.95
    },
    {
        "question": "帮我定个会议室",
        "intent_type": "action",
        "target_tool": "book_meeting_room",
        "confidence": 0.9
    }
]
```

```bash
python scripts/manage_intents.py import --file intents.json
```

### 从知识库自动生成 QA 意图

```bash
# 预览 (不实际导入)
python scripts/manage_intents.py generate-qa --per-doc 3 --dry-run

# 实际生成 (每份文档生成 3 个问题)
python scripts/manage_intents.py generate-qa --per-doc 3

# 限制处理文档数
python scripts/manage_intents.py generate-qa --per-doc 5 --max-docs 20
```

LLM 读取知识库文档内容，自动生成用户可能问的问题并写入意图库。

### 查看与管理

```bash
# 列出所有
python scripts/manage_intents.py list
python scripts/manage_intents.py list --limit 20 --offset 10

# 测试匹配 (>> 标记表示命中)
python scripts/manage_intents.py search --query "休假怎么申请"

# 删除
python scripts/manage_intents.py delete --id <intent_id>

# 统计
python scripts/manage_intents.py stats

# 重建
python scripts/manage_intents.py reset
```

## 配置选项

在 `.env` 中调整:

```bash
# 意图匹配阈值 — action 意图相似度 ≥ 0.85 才命中
INTENT_MATCH_THRESHOLD=0.85

# 知识库检索阈值 — score ≥ 0.65 才采用
KB_MATCH_THRESHOLD=0.65

# 意图匹配库 Collection 名称
INTENT_COLLECTION=intent_examples

# LLM
LLM_MODEL=gpt-4o
LLM_TEMPERATURE=0.1

# Embedding
EMBEDDING_MODEL=text-embedding-3-large
EMBEDDING_DIM=1024
EMBEDDING_PROVIDER=openai

# Milvus
MILVUS_URI=http://localhost:19530
MILVUS_COLLECTION=enterprise_knowledge

# MySQL 8.0
DATABASE_URL=mysql+asyncmy://root:root@localhost:13306/agent
```

## 可用工具

| 工具 | 说明 | 需确认 |
|------|------|--------|
| `search_contact` | 查询通讯录 | 否 |
| `send_email` | 发送邮件 | 是 |
| `query_calendar` | 查询日程 | 否 |
| `book_meeting_room` | 预订会议室 | 是 |

## 多轮对话示例

```
用户: 帮我定个会议室
Agent: 执行 book_meeting_room 还缺少以下信息:
        - room (会议室名称)
        - date (会议日期)
        - start_time (开始时间)
        - end_time (结束时间)
        - topic (会议主题)
       请补充后重新告诉我。

用户: 明天上午9:30-10:00，5号会议室，项目评审会
Agent: 即将执行 预订会议室
       参数:
        - room: 5号会议室
        - date: 2026-06-05
        - start_time: 09:30
        - end_time: 10:00
        - topic: 项目评审会
       请回复「确认」来执行，回复「取消」放弃操作。

用户: 确认
Agent: 会议室预订成功
       会议室: 5号会议室
       日期: 2026-06-05
       时间: 09:30 - 10:00
       主题: 项目评审会
```

## 技术栈

Python 3.12 | LangGraph 1.0+ | LangChain 1.0+ | pymilvus 3.0 | FastAPI | MySQL 8.0
