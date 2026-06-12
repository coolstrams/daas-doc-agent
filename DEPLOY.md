# 部署手册

> 适用版本: daas-doc-agent v0.1.0 | Python 3.12 | Poetry 1.8.2 | pymilvus 3.0

---

## 目录

1. [开发环境 (dev)](#1-开发环境)
2. [测试环境 (staging)](#2-测试环境)
3. [生产环境 (prod)](#3-生产环境)
4. [常见问题](#4-常见问题)

---

## 1. 开发环境

**目标**: 本地快速启动，支持热重载、断点调试。

### 1.1 系统要求

| 组件 | 最低版本 | 说明 |
|------|----------|------|
| Python | 3.12.x | 必须 3.12 |
| Poetry | 1.8.2+ | 包管理 |
| Docker | 24+ | 运行 MySQL / Milvus 容器 |
| 内存 | 8 GB | Milvus 推荐 4GB+ 空闲 |
| 磁盘 | 10 GB | Milvus 数据 + MySQL 数据 |

### 1.2 首次安装

```bash
# 1. 克隆项目
git clone <repo-url> daas-doc-agent
cd daas-doc-agent

# 2. 复制环境变量
cp .env.example .env

# 3. 编辑 .env，填入 API Key 等配置

# 4. 启动 MySQL 8.0 容器
docker run -d \
  --name agent-mysql \
  -p 13306:3306 \
  -e MYSQL_ROOT_PASSWORD=root \
  -e MYSQL_DATABASE=agent \
  -e MYSQL_CHARACTER_SET_SERVER=utf8mb4 \
  -e MYSQL_COLLATION_SERVER=utf8mb4_unicode_ci \
  mysql:8.0

# 5. 启动 Milvus Standalone (Docker)
wget https://github.com/milvus-io/milvus/releases/download/v2.4.0/milvus-standalone-docker-compose.yml -O docker-compose-milvus.yml
docker compose -f docker-compose-milvus.yml up -d

# 6. 等待服务就绪
until docker exec agent-mysql mysqladmin ping -uroot -proot --silent; do
  echo "等待 MySQL 启动..."
  sleep 2
done
echo "MySQL 已就绪"

# 7. 安装依赖
poetry install --with dev

# 8. 激活虚拟环境
poetry shell
```

### 1.3 .env 开发配置

```bash
# LLM
OPENAI_API_KEY=sk-your-key
OPENAI_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini          # 开发用 mini，生产切 gpt-4o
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
INTENT_MATCH_THRESHOLD=0.85
KB_MATCH_THRESHOLD=0.65

# 数据库 (MySQL 8.0)
DATABASE_URL=mysql+asyncmy://root:root@localhost:13306/agent

# 服务
HOST=127.0.0.1
PORT=8000
DEBUG=true

# Windows 编码 (Windows 用户需要)
PYTHONIOENCODING=utf-8
```

### 1.4 初始化知识库 & 意图库

```bash
# 初始化 Milvus Collection (enterprise_knowledge)
python scripts/init_milvus.py

# 初始化意图匹配库 (intent_examples)
python scripts/manage_intents.py init

# 批量构建知识库 (将企业文档放入 企业知识库文档/ 目录)
python scripts/build_knowledge_base.py --dir 企业知识库文档/

# 从知识库自动生成 QA 意图对
python scripts/manage_intents.py generate-qa --per-doc 3

# 手动添加 action 意图
python scripts/manage_intents.py add \
    --question "帮我定个会议室" \
    --intent action \
    --tool book_meeting_room

python scripts/manage_intents.py add \
    --question "帮我查张三的电话" \
    --intent action \
    --tool search_contact
```

### 1.5 启动开发服务

```bash
# 方式一: uvicorn 热重载 (推荐)
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload

# 方式二: poetry 脚本
poetry run uvicorn api.main:app --reload

# 方式三: 带调试日志
uvicorn api.main:app --reload --log-level debug
```

### 1.6 验证

```bash
# 健康检查
curl http://127.0.0.1:8000/health

# 测试对话 (QA)
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "test", "message": "休假流程怎么提"}'

# 测试工具调用
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "test2", "message": "帮我查张三的电话"}'

# 查看 API 文档
# 浏览器打开: http://127.0.0.1:8000/docs
```

### 1.7 运行测试

```bash
# 全部测试
poetry run pytest -v

# 带覆盖率
poetry run pytest --cov=core --cov=knowledge --cov=tools --cov-report=html

# 单个文件
poetry run pytest tests/test_graph.py -v

# 按关键词筛选
poetry run pytest -k "intent"
```

---

## 2. 测试环境

**目标**: 模拟生产配置，用于集成测试、性能测试、QA 验证。

### 2.1 架构

```
┌──────────────┐
│   Nginx      │ :80 → :8000
│   (可选)      │
└──────┬───────┘
       │
┌──────┴───────┐     ┌──────────────┐     ┌──────────────┐
│  FastAPI     │────▶│  Milvus      │     │  MySQL 8.0   │
│  (Docker)    │     │  (Docker)    │     │  (Docker)    │
│  :8000       │     │  :19530      │     │  :3306       │
└──────────────┘     └──────────────┘     └──────────────┘
```

### 2.2 Docker Compose

```yaml
# docker-compose.staging.yml
version: "3.8"

services:
  mysql:
    image: mysql:8.0
    environment:
      MYSQL_ROOT_PASSWORD: agent_test_pwd
      MYSQL_DATABASE: agent_staging
      MYSQL_CHARACTER_SET_SERVER: utf8mb4
      MYSQL_COLLATION_SERVER: utf8mb4_unicode_ci
    ports:
      - "13306:3306"
    volumes:
      - mysql_staging:/var/lib/mysql
    healthcheck:
      test: ["CMD", "mysqladmin", "ping", "-uroot", "-pagent_test_pwd"]
      interval: 5s
      retries: 10

  etcd:
    image: quay.io/coreos/etcd:v3.5.5
    environment:
      ETCD_AUTO_COMPACTION_MODE: revision
      ETCD_AUTO_COMPACTION_RETENTION: "1000"
      ETCD_QUOTA_BACKEND_BYTES: "4294967296"
    volumes:
      - etcd_staging:/etcd
    command: etcd -advertise-client-urls=http://127.0.0.1:2379 -listen-client-urls http://0.0.0.0:2379 --data-dir /etcd

  minio:
    image: minio/minio:RELEASE.2023-03-20T20-16-18Z
    environment:
      MINIO_ROOT_USER: minioadmin
      MINIO_ROOT_PASSWORD: minioadmin
    volumes:
      - minio_staging:/minio_data
    command: minio server /minio_data --console-address ":9001"
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9000/minio/health/live"]
      interval: 5s
      retries: 5

  milvus:
    image: milvusdb/milvus:v2.4.0
    depends_on:
      etcd:
        condition: service_started
      minio:
        condition: service_healthy
    environment:
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
      MINIO_ACCESS_KEY_ID: minioadmin
      MINIO_SECRET_ACCESS_KEY: minioadmin
    ports:
      - "19530:19530"
      - "9091:9091"
    volumes:
      - milvus_staging:/var/lib/milvus
    command: milvus run standalone

  agent:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    env_file:
      - .env.staging
    depends_on:
      mysql:
        condition: service_healthy
      milvus:
        condition: service_started
    restart: unless-stopped
    volumes:
      - ./企业知识库文档:/app/企业知识库文档:ro

volumes:
  mysql_staging:
  etcd_staging:
  minio_staging:
  milvus_staging:
```

### 2.3 测试环境 .env.staging

```bash
# LLM
OPENAI_API_KEY=sk-staging-key
OPENAI_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o
LLM_TEMPERATURE=0.1

# Embedding
EMBEDDING_MODEL=text-embedding-3-large
EMBEDDING_DIM=1024
EMBEDDING_PROVIDER=openai

# Milvus
MILVUS_URI=http://milvus:19530
MILVUS_COLLECTION=enterprise_knowledge

# 意图匹配库
INTENT_COLLECTION=intent_examples
INTENT_MATCH_THRESHOLD=0.85
KB_MATCH_THRESHOLD=0.65

# MySQL 8.0
DATABASE_URL=mysql+asyncmy://root:agent_test_pwd@mysql:3306/agent_staging

# 服务
HOST=0.0.0.0
PORT=8000
DEBUG=false
```

### 2.4 启动测试环境

```bash
# 1. 准备配置
cp .env.staging.example .env.staging
# 编辑 .env.staging，填入真实 API Key

# 2. 构建并启动
docker compose -f docker-compose.staging.yml up -d

# 3. 初始化 (首次)
docker compose -f docker-compose.staging.yml exec agent \
  python scripts/init_milvus.py

docker compose -f docker-compose.staging.yml exec agent \
  python scripts/manage_intents.py init

docker compose -f docker-compose.staging.yml exec agent \
  python scripts/build_knowledge_base.py --dir 企业知识库文档/

docker compose -f docker-compose.staging.yml exec agent \
  python scripts/manage_intents.py generate-qa --per-doc 3

# 4. 健康检查
curl http://localhost:8000/health
```

---

## 3. 生产环境

**目标**: 高可用、可扩展、可观测。

### 3.1 生产 .env

```bash
# LLM
OPENAI_API_KEY=sk-prod-key
OPENAI_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o
LLM_TEMPERATURE=0.0               # 生产用最低温度保证一致性
# ⚠️ 生产环境建议通过 K8s Secret 注入

# Embedding
EMBEDDING_MODEL=text-embedding-3-large
EMBEDDING_DIM=1024
EMBEDDING_PROVIDER=openai

# Milvus Cluster
MILVUS_URI=http://milvus-proxy.milvus.svc.cluster.local:19530
MILVUS_TOKEN=${MILVUS_TOKEN}
MILVUS_COLLECTION=enterprise_knowledge

# 意图匹配库
INTENT_COLLECTION=intent_examples
INTENT_MATCH_THRESHOLD=0.85
KB_MATCH_THRESHOLD=0.65

# MySQL 8.0
DATABASE_URL=mysql+asyncmy://agent:${DB_PASSWORD}@mysql-primary.db.svc:3306/agent

# 服务
HOST=0.0.0.0
PORT=8000
DEBUG=false
LOG_LEVEL=info
```

### 3.2 Nginx 反向代理 (SSE 关键配置)

```nginx
location /api/chat {
    proxy_pass http://agent_backend;

    proxy_buffering off;                 # ← 禁用缓冲, SSE 必须
    proxy_cache off;
    proxy_read_timeout 120s;             # ← 长连接超时
    proxy_http_version 1.1;
    chunked_transfer_encoding on;
    gzip off;                            # ← SSE 禁用压缩
}
```

### 3.3 关键监控指标

| 指标 | 告警阈值 | 说明 |
|------|----------|------|
| `request_latency_p95` | > 5s | P95 响应延迟 |
| `request_error_rate` | > 1% | 错误率 |
| `llm_call_latency_p95` | > 10s | LLM 调用延迟 |
| `milvus_search_latency_p95` | > 500ms | 向量检索延迟 |
| `active_sessions` | — | 活跃会话数 |
| `cpu_usage` | > 80% | 触发 HPA 扩容 |
| `memory_usage` | > 80% | 触发 HPA 扩容 |

### 3.4 部署命令速查

```bash
# ── K8s 部署 ──
kubectl create namespace production
kubectl apply -f deploy/agent-config.yaml -n production
kubectl create secret generic agent-secrets \
  --from-literal=OPENAI_API_KEY=sk-xxx \
  --from-literal=DB_PASSWORD=xxx \
  -n production
kubectl apply -f deploy/agent-deployment.yaml -n production

# ── Milvus 维护 ──
# 意图库搜索测试
python scripts/manage_intents.py search --query "测试查询"

# 意图库统计
python scripts/manage_intents.py stats
```

---

## 4. 常见问题

### 4.1 pymilvus 3.0 API 兼容

pymilvus 3.0 的 `create_index` API 与 2.x 不同，需要使用 `IndexParams` 对象:

```python
from pymilvus.milvus_client.index import IndexParams

index_params = IndexParams()
index_params.add_index(
    field_name="embedding",
    index_type="IVF_FLAT",
    metric_type="COSINE",
    nlist=1024,
)
client.create_index(collection_name=col_name, index_params=index_params)
```

`describe_index` 也需要 `index_name` 参数而非 `field_name`。

### 4.2 Milvus 连接失败

```bash
# 检查 Milvus 状态
curl http://localhost:9091/healthz

# 确认 .env 中 MILVUS_URI 正确
# Docker: MILVUS_URI=http://localhost:19530
```

### 4.3 SSE 流式输出不工作

检查 Nginx 配置:
- `proxy_buffering off;`
- `proxy_cache off;`
- `gzip off;` (对 SSE 端点)
- `X-Accel-Buffering: no` 响应头

### 4.4 中文日志乱码 (Windows)

在 `.env` 中添加:
```bash
PYTHONIOENCODING=utf-8
```

`api/main.py` 已内置 Windows UTF-8 修复逻辑。

### 4.5 知识库检索返回 0 结果

- 检查 `init_milvus.py` 是否执行成功
- 确认 `build_knowledge_base.py` 有入库记录
- 检查 `.env` 中 `KB_MATCH_THRESHOLD` 是否过高（默认 0.65）
- 用 `manage_intents.py search --query "..."` 测试向量相似度

### 4.6 LLM 调用超时

```bash
# 增加超时时间
# .env 中添加:
LLM_REQUEST_TIMEOUT=60
```

---

> **版本**: v2.0 | **维护者**: 开发团队 | **更新**: 2026-06-08
