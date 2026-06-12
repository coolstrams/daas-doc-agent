# 通用对话 Agent 设计文档

> **技术栈**: Python 3.12, LangGraph 1.0+, LangChain 1.0+, pymilvus 3.0, FastAPI, MySQL 8.0
> **设计目标**: 多轮对话上下文、意图匹配库、知识库RAG、工具调用、流式输出

---

## 目录

1. [系统架构总览](#1-系统架构总览)
2. [LangGraph 状态机设计](#2-langgraph-状态机设计)
3. [意图识别 — 三级管道](#3-意图识别--三级管道)
4. [意图匹配库](#4-意图匹配库)
5. [知识库 RAG 模块](#5-知识库rag模块)
6. [工具调用模块](#6-工具调用模块)
7. [多轮对话 & 参数补全](#7-多轮对话--参数补全)
8. [对话管理模块](#8-对话管理模块)
9. [流式输出接口](#9-流式输出接口)
10. [项目目录结构](#10-项目目录结构)

---

## 1. 系统架构总览

### 1.1 整体流程

```
┌──────────┐    ┌─────────────────────────────────────────────────────┐
│ 用户输入  │───▶│               intent_analysis (三级管道)             │
│(多轮上下文)│    │                                                     │
└──────────┘    │  ① intent_examples 库匹配 action 意图 (sim ≥ 0.85)  │
                │  ② enterprise_knowledge 检索 qa 意图 (score ≥ 0.65) │
                │  ③ 都不匹配 → chitchat 兜底                          │
                └──────────────────────┬──────────────────────────────┘
                                       │
              ┌────────────────────────┼────────────────────────┐
              ▼                        ▼                        ▼
      ┌──────────────┐        ┌──────────────┐        ┌──────────────┐
      │   QA 分支     │        │  Action 分支   │        │  Chitchat    │
      │ 知识库检索    │        │ 参数校验+补全  │        │ 闲聊回复     │
      │ RAG 生成      │        │ 确认+工具执行  │        │              │
      └──────────────┘        └──────────────┘        └──────────────┘
              │                        │                        │
              └────────────────────────┼────────────────────────┘
                                       ▼
                             ┌──────────────────┐
                             │   流式输出响应     │
                             │   SSE             │
                             └──────────────────┘
```

**核心变化**: 意图识别不再调用 LLM，改为向量相似度匹配。action 意图走 intent_examples 库，qa 意图走 enterprise_knowledge 库，都匹配不到则直接 LLM 闲聊。

### 1.2 核心组件

| 组件 | 职责 | 核心技术 |
|------|------|----------|
| **Gateway** | API入口、会话管理 | FastAPI + SSE |
| **Intent Pipeline** | 三级意图匹配 (action库 → KB → chitchat) | Milvus 向量相似度 |
| **Intent Store** | 意图匹配库 CRUD + 检索 | pymilvus 3.0 + Embedding |
| **RAG Pipeline** | 知识库检索、答案生成 | Milvus + LangChain |
| **Tool Registry** | 工具注册、参数校验、执行调度 | Pydantic + Callable |
| **Memory Manager** | 多轮对话上下文管理 | LangGraph Checkpointer |
| **Output Adapter** | 流式输出、Token级推送 | asyncio + SSE |

---

## 2. LangGraph 状态机设计

### 2.1 状态定义

AgentState 是 dict 子类，通过 property 访问器提供类型化读写。LangGraph 节点间传递普通 dict，各节点入口做 `AgentState(state)` 包装。

```python
# core/state.py
class Intent:
    """意图识别结果"""
    intent_type: Literal["qa", "action", "chitchat", "unclear"]
    confidence: float
    entities: dict[str, Any]
    clarification_needed: str | None
    target_tool: str | None
    target_params: dict[str, Any] | None

class AgentState(dict):
    """LangGraph 共享状态 (dict 子类)"""
    # 核心字段:
    messages: list[BaseMessage]          # 消息历史 (add_messages reducer)
    intent: dict | None                  # 意图识别结果
    retrieved_docs: list[dict]           # RAG 检索文档
    tool_result: dict | None             # 工具执行结果
    final_response: str                  # 最终回复
    clarification_count: int             # 澄清轮次计数
    pending_confirmation: dict | None    # 待确认操作
    error: str | None                    # 错误信息
```

### 2.2 图结构

```
START → intent_analysis ──┬── unclear ──→ clarification ──→ intent_analysis (loop)
                          ├── qa ────────→ knowledge_retrieval → answer_generation → END
                          ├── action ─────→ tool_execution → END
                          └── chitchat ───→ chitchat_response → END

澄清循环最多 MAX_CLARIFICATION_ROUNDS (2) 轮，超限后降级为 chitchat。
```

```python
# core/graph.py — 核心路由
def route_by_intent(state: GraphState) -> str:
    intent = state.get("intent", {})
    intent_type = intent.get("intent_type", "chitchat")

    if intent_type == "unclear" and state.get("clarification_count", 0) >= 2:
        return "chitchat_response"

    return {
        "unclear": "clarification",
        "qa": "knowledge_retrieval",
        "action": "tool_execution",
        "chitchat": "chitchat_response",
    }.get(intent_type, "chitchat_response")
```

### 2.3 节点清单

| 节点 | 文件 | 职责 |
|------|------|------|
| `intent_analysis` | `core/nodes/intent_analysis.py` | 三级管道匹配 + pending 状态处理 |
| `clarification` | `core/nodes/clarification.py` | 需求澄清追问 |
| `knowledge_retrieval` | `core/nodes/knowledge_retrieval.py` | 知识库检索 (复用预检索结果) |
| `answer_generation` | `core/nodes/answer_generation.py` | RAG 答案生成 |
| `tool_execution` | `core/nodes/tool_execution.py` | 参数校验 + 确认 + 工具执行 |
| `chitchat_response` | `core/nodes/chitchat_response.py` | 闲聊回复 |
| `agent_fallback` | `core/nodes/fallback.py` | 异常兜底 |

---

## 3. 意图识别 — 三级管道

意图识别不再调用 LLM，而是通过向量相似度匹配的三级管道:

```
用户输入
  │
  ├─ ① pending 状态? ── 确认/取消/补参数 ──▶ 直接返回
  │
  ├─ ② intent_examples 库匹配 (action 意图, sim ≥ 0.85)
  │     └─ 命中 → 返回 action + target_tool (丢弃示例参数)
  │
  ├─ ③ enterprise_knowledge 库检索 (qa 意图, score ≥ 0.65)
  │     └─ 命中 → 返回 qa + retrieved_docs
  │
  └─ ④ 都不匹配 → chitchat 兜底
```

### 3.1 两个阈值

| 阈值 | 默认值 | 用途 |
|------|--------|------|
| `INTENT_MATCH_THRESHOLD` | 0.85 | intent_examples 库 action 意图匹配 |
| `KB_MATCH_THRESHOLD` | 0.65 | enterprise_knowledge 库 qa 意图匹配 |

两个阈值独立配置，因为 action 匹配要求更精确（相似问题→相同工具），而知识库语义匹配范围更宽。

### 3.2 确认/取消检测

```
_CONFIRM_KEYWORDS = {"确认", "是", "好的", "可以", "行", "ok", "yes", "y", "对", "好", "执行"}
_CANCEL_KEYWORDS  = {"取消", "不", "否", "算了", "别", "no", "n", "cancel", "不要", "不用"}
```

pending 状态下用户回复确认关键词 → 直接执行；取消关键词 → 清除 pending 并回复"已取消"。

---

## 4. 意图匹配库

### 4.1 设计思路

将「问题 → 意图」关系对存入 Milvus `intent_examples` collection，用户提问时通过向量相似度匹配。命中则直接使用库中意图，跳过 LLM 推断。

**action 意图**: 库中的 target_params 仅为示例，实际执行时丢弃（设为 `{}`），由 tool_execution 检测缺失参数并触发 `collecting_params` 流程。

### 4.2 Collection Schema

```
Collection: intent_examples
  - id (VARCHAR, PK): UUID
  - question (VARCHAR): 问题文本
  - question_embedding (FLOAT_VECTOR, dim=1024): 问题向量
  - intent_type (VARCHAR): qa / action / chitchat / unclear
  - confidence (FLOAT): 置信度
  - entities_json (VARCHAR): 实体 JSON
  - target_tool (VARCHAR): 目标工具名
  - target_params_json (VARCHAR): 工具参数 JSON (示例)
  - created_at (INT64): 创建时间戳
```

### 4.3 维护脚本

```bash
# 初始化 collection
python scripts/manage_intents.py init

# 添加单条
python scripts/manage_intents.py add \
    --question "帮我定个会议室" \
    --intent action \
    --tool book_meeting_room

# 批量导入 JSON
python scripts/manage_intents.py import --file intents.json

# 列表 / 搜索 / 删除 / 统计 / 重建
python scripts/manage_intents.py list
python scripts/manage_intents.py search --query "休假怎么申请"
python scripts/manage_intents.py delete --id <id>
python scripts/manage_intents.py stats
python scripts/manage_intents.py reset

# 从知识库文档自动生成 QA 意图
python scripts/manage_intents.py generate-qa --per-doc 3 --max-docs 50
```

---

## 5. 知识库RAG模块

### 5.1 架构

```
┌─────────────────────────────────────────────────────────┐
│                    离线构建（一次性）                       │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌───────┐ │
│  │ 文档解析  │──▶│ 文本分块  │──▶│ 向量嵌入  │──▶│Milvus │ │
│  │docx/pdf/ │   │ 500 char │   │Embedding │   │Store  │ │
│  │txt/md    │   │overlap 50│   │1024 dim  │   │       │ │
│  └──────────┘   └──────────┘   └──────────┘   └───────┘ │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                    在线检索（对话时）                       │
│  ┌──────────┐   ┌──────────┐   ┌──────────────────────┐ │
│  │ Query    │──▶│ 向量检索  │──▶│ LLM 生成 (RAG)       │ │
│  │ 直接检索  │   │ Milvus   │   │ 带参考资料上下文       │ │
│  │          │   │ top_k=5  │   │                      │ │
│  └──────────┘   └──────────┘   └──────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

### 5.2 关键设计点

- **预检索复用**: intent_analysis 阶段已检索 enterprise_knowledge，knowledge_retrieval 节点检测到 `retrieved_docs` 已有数据时直接复用，不再重复搜索。
- **无分类过滤**: 不再按 category 过滤，避免因元数据不一致导致零结果。
- **阈值**: score < 0.65 的结果直接丢弃，降低噪音。

### 5.3 Milvus Collection Schema

```python
# knowledge/schema.py
ENTERPRISE_KNOWLEDGE = {
    "collection_name": "enterprise_knowledge",
    "fields": [
        {"name": "id", "dtype": "VARCHAR", "max_length": 64, "is_primary": True},
        {"name": "content", "dtype": "VARCHAR", "max_length": 65535},
        {"name": "embedding", "dtype": "FLOAT_VECTOR", "dim": 1024},
        {"name": "source", "dtype": "VARCHAR", "max_length": 512},
        {"name": "title", "dtype": "VARCHAR", "max_length": 256},
        {"name": "chunk_index", "dtype": "INT64"},
        {"name": "category", "dtype": "VARCHAR", "max_length": 128},
        {"name": "created_at", "dtype": "INT64"},
    ],
}
```

---

## 6. 工具调用模块

### 6.1 当前工具列表

| 工具 | 文件 | 需确认 | 必填参数 |
|------|------|--------|----------|
| `send_email` | `tools/builtins/email.py` | 是 | to, subject, body |
| `search_contact` | `tools/builtins/contacts.py` | 否 | name |
| `query_calendar` | `tools/builtins/calendar.py` | 否 | date |
| `book_meeting_room` | `tools/builtins/meeting_room.py` | 是 | room, date, start_time, end_time, topic |

### 6.2 工具执行流程

```
tool_execution_node
  │
  ├─ ① 参数完整性校验
  │     └─ 缺少必填参数 → 返回 pending_confirmation (collecting_params=True)
  │                       等待用户补充参数
  │
  ├─ ② 确认机制 (require_confirmation 且未被确认)
  │     └─ 返回确认提示 → 等待用户回复「确认」/「取消」
  │
  └─ ③ 执行工具 → 格式化结果 → 返回 final_response
```

### 6.3 工具注册

```python
# tools/registry.py — 单例模式
class ToolRegistry:
    def register(self, tool: ToolDefinition): ...
    def get(self, name: str) -> ToolDefinition | None: ...
    def list_tools_prompt(self) -> str: ...   # 生成 LLM prompt 文本
    async def execute(self, name: str, params: dict) -> ToolResult: ...
```

---

## 7. 多轮对话 & 参数补全

### 7.1 参数补全流程 (collecting_params)

用户一句话可能无法提供工具的所有必填参数，系统通过 `collecting_params` 机制实现多轮参数收集:

```
用户: "帮我定个会议室"
  → intent_examples 匹配 → action + book_meeting_room
  → tool_execution 检测缺少 room, date, start_time, end_time, topic
  → 返回 pending_confirmation: {collecting_params: True, missing: [...]}
  → 回复: "执行 book_meeting_room 还缺少以下信息: room, date, ..."

用户: "明天上午9:30-10:00，5号会议室，项目评审会"
  → intent_analysis 检测 pending + collecting_params
  → 调用 _extract_params_from_message() 用 LLM 提取参数
  → 合并已有参数 → 返回完整的 target_params
  → tool_execution 再次校验 → 参数齐全 → 确认 → 执行
```

### 7.2 确认流程

- `require_confirmation=True` 的工具（发邮件、定会议室）执行前必须用户确认
- 参数补全后仍需确认（`is_collecting` 检查防止跳过确认）
- 确认后执行，取消后清除 pending

---

## 8. 对话管理模块

### 8.1 多轮上下文策略

```python
# memory/manager.py
class ConversationManager:
    MAX_WINDOW = 10       # 完整保留的消息轮数
    SUMMARY_WINDOW = 5     # 传给意图分析的摘要轮数
```

- LangGraph MemorySaver 通过 `thread_id` 持久化会话状态
- 生产环境可替换为 PostgresSaver 或 SqliteSaver

### 8.2 会话生命周期

```
session_id (UUID) → thread_id (LangGraph)
                 → created_at
                 → last_active
                 → messages[] (持久化)
```

---

## 9. 流式输出接口

### 9.1 SSE 事件类型

| Event | 触发时机 | data 内容 |
|-------|----------|-----------|
| `intent` | 意图识别完成 | `{intent_type, confidence}` |
| `searching` | 开始检索知识库 | `{status: "检索知识库中..."}` |
| `token` | LLM 流式生成中 | `{content: "..."}` |
| `sources` | RAG 引用来源 | `[{title, source, score}]` |
| `tool_call` | 工具待确认 | `{tool, params, awaiting_confirmation}` |
| `tool_result` | 工具执行完成 | `{success, tool}` |
| `done` | 流结束 | `{status: "completed"}` |
| `error` | 异常 | `{message, detail}` |

### 9.2 关键实现

- 非流式节点（answer_generation, chitchat_response, tool_execution）的结果通过 `on_chain_end` 事件捕获 `final_response`，转为 TOKEN 事件发送
- `tool_execution` 额外捕获 `pending_confirmation` 和 `tool_result` 发送对应事件

---

## 10. 项目目录结构

```
daas-doc-agent3/
├── DESIGN.md
├── DEPLOY.md
├── README.md
├── pyproject.toml
├── .env
├── .gitignore
│
├── api/                          # API 层 (FastAPI)
│   ├── __init__.py
│   ├── main.py                   # FastAPI 入口 (含 Windows UTF-8 修复)
│   ├── dependencies.py
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── chat.py               # POST /api/chat  SSE 流式对话
│   │   ├── sessions.py           # 会话管理
│   │   ├── knowledge.py          # 知识库上传
│   │   └── feedback.py           # 反馈接口
│   └── middleware/
│       └── cors.py
│
├── core/                         # Agent 核心
│   ├── __init__.py
│   ├── state.py                  # Intent + AgentState 定义
│   ├── graph.py                  # LangGraph 图构建 + 路由
│   ├── config.py                 # 全局配置 (环境变量)
│   ├── retry.py                  # LLM 调用重试
│   └── nodes/
│       ├── __init__.py
│       ├── intent_analysis.py    # 三级管道意图识别
│       ├── clarification.py      # 需求澄清
│       ├── knowledge_retrieval.py# 知识检索 (复用预检索)
│       ├── answer_generation.py  # RAG 答案生成
│       ├── tool_execution.py     # 工具执行 + 参数校验 + 确认
│       ├── chitchat_response.py  # 闲聊回复
│       └── fallback.py           # 兜底
│
├── knowledge/                    # 知识库模块
│   ├── __init__.py
│   ├── schema.py                 # Milvus Collection Schema (含 intent_examples)
│   ├── loader.py                 # 文档加载 + 分块
│   ├── embedder.py               # Embedding + Milvus 检索
│   ├── intent_store.py           # 意图匹配库 CRUD + 向量检索
│   └── models.py                 # Pydantic 模型
│
├── tools/                        # 工具模块
│   ├── __init__.py
│   ├── registry.py               # 工具注册中心 (单例)
│   ├── base.py                   # ToolDefinition + ToolResult
│   └── builtins/
│       ├── __init__.py
│       ├── email.py              # 发送邮件
│       ├── contacts.py           # 通讯录查询
│       ├── calendar.py           # 日程查询
│       └── meeting_room.py       # 会议室预订
│
├── memory/                       # 对话记忆模块
│   ├── __init__.py
│   └── manager.py                # 上下文窗口管理
│
├── llm/                          # LLM 适配层
│   ├── __init__.py
│   ├── factory.py                # ChatModel 工厂
│   └── prompts.py                # Prompt 模板集中管理
│
├── scripts/                      # 运维脚本
│   ├── init_milvus.py            # 初始化 Milvus Collection
│   ├── build_knowledge_base.py   # 批量构建知识库
│   ├── manage_intents.py         # 意图匹配库维护
│   └── seed_data.py              # 种子数据
│
├── tests/                        # 测试
│   ├── conftest.py
│   ├── test_intent.py
│   ├── test_graph.py
│   ├── test_rag.py
│   └── test_tools.py
│
└── 企业知识库文档/                 # 待入库文档 (gitignore)
    ├── HR/
    ├── 财务/
    └── 技术/
```

---

## 附录 A: 环境变量

```bash
# .env

# LLM
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o
LLM_TEMPERATURE=0.1

# Embedding
EMBEDDING_MODEL=text-embedding-3-large
EMBEDDING_DIM=1024
EMBEDDING_PROVIDER=openai

# Milvus
MILVUS_URI=http://localhost:19530
MILVUS_COLLECTION=enterprise_knowledge

# 意图匹配库
INTENT_COLLECTION=intent_examples
INTENT_MATCH_THRESHOLD=0.85       # action 意图匹配阈值
KB_MATCH_THRESHOLD=0.65           # 知识库检索阈值

# 数据库 (MySQL 8.0)
DATABASE_URL=mysql+asyncmy://root:root@localhost:13306/agent

# 服务
HOST=0.0.0.0
PORT=8000
DEBUG=true

# Windows 编码
PYTHONIOENCODING=utf-8
```

## 附录 B: 核心依赖

```toml
# pyproject.toml (核心)
[tool.poetry.dependencies]
python = "^3.12"
langgraph = "^1.0.0"
langchain = "^1.0.0"
langchain-core = "^1.0.0"
langchain-openai = "^1.0.0"
langchain-community = "^1.0.0"
pymilvus = "^3.0.0"             # 注意: 3.0 API 有变化
fastapi = "^0.115.0"
uvicorn = {extras = ["standard"], version = "^0.32.0"}
pydantic = "^2.0.0"
sqlalchemy = "^2.0.0"
asyncmy = "^0.2.0"              # MySQL 异步驱动
python-dotenv = "^1.0.0"
```

---

> **文档版本**: v2.0 | **最后更新**: 2026-06-08
