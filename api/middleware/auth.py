"""API Key 鉴权中间件"""

from fastapi import Request
from fastapi.responses import JSONResponse

from core.config import config


async def api_key_middleware(request: Request, call_next):
    """验证 X-API-Key 请求头，仅对 /api/* 路径生效"""
    if request.url.path.startswith("/api/"):
        api_key = config.API_KEY
        if api_key:
            client_key = request.headers.get("X-API-Key", "")
            if client_key != api_key:
                return JSONResponse(
                    status_code=401,
                    content={"detail": "未授权：缺少或无效的 API Key"},
                )
    return await call_next(request)
