"""FastAPI 应用入口"""

import logging
import sys
import time
import uuid
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from core.config import config

# ── 强制 UTF-8 (修复 Windows 控制台中文乱码) ──────────────
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── 日志 ────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.DEBUG if config.DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("daas-doc-agent")

# ── Lifespan ────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    from api.dependencies import on_startup, on_shutdown

    logger.info(f"Agent 启动中... (debug={config.DEBUG})")
    await on_startup()
    logger.info("Agent 就绪")
    yield
    await on_shutdown()
    logger.info("Agent 已关闭")


# ── App ─────────────────────────────────────────────────────

app = FastAPI(
    title="DaaS Doc Agent",
    version="0.1.0",
    description="通用对话 Agent — 意图识别 + RAG + 工具调用",
    lifespan=lifespan,
)

# ── 中间件 ──────────────────────────────────────────────────

from api.middleware.cors import setup_cors
from api.middleware.auth import api_key_middleware

setup_cors(app)
app.middleware("http")(api_key_middleware)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    """请求日志 + 计时"""
    req_id = request.headers.get("X-Request-Id", uuid.uuid4().hex[:12])
    start = time.time()

    response = await call_next(request)

    elapsed = (time.time() - start) * 1000
    logger.info(
        f"[{req_id}] {request.method} {request.url.path} → {response.status_code} ({elapsed:.0f}ms)"
    )
    response.headers["X-Request-Id"] = req_id
    return response


# ── 全局异常处理 ────────────────────────────────────────────


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception(f"未处理异常: {request.url.path} — {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "服务器内部错误", "error": str(exc) if config.DEBUG else ""},
    )


# ── 路由注册 ────────────────────────────────────────────────

from api.routes.chat import router as chat_router
from api.routes.sessions import router as sessions_router
from api.routes.knowledge import router as knowledge_router
from api.routes.feedback import router as feedback_router

app.include_router(chat_router)
app.include_router(sessions_router)
app.include_router(knowledge_router)
app.include_router(feedback_router)


# ── Health Check ────────────────────────────────────────────

@app.get("/")
async def root():
    """前端入口"""
    static_dir = Path(__file__).parent.parent / "static"
    return FileResponse(static_dir / "index.html")


@app.get("/health")
async def health():
    from core.metrics import get_total_usage, get_request_count
    return {
        "status": "ok",
        "version": "0.1.0",
        "requests_served": get_request_count(),
    }


@app.get("/metrics")
async def metrics():
    """返回简要的监控指标"""
    from core.metrics import get_total_usage, get_request_count
    return {
        "requests_total": get_request_count(),
        "token_usage": get_total_usage(),
    }


# ── 静态文件 ────────────────────────────────────────────────

static_dir = Path(__file__).parent.parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ── 启动入口 ────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=config.HOST,
        port=config.PORT,
        reload=config.DEBUG,
        log_level="debug" if config.DEBUG else "info",
    )
