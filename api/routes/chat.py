"""对话接口 — SSE 流式输出"""

import json
import logging
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from core.graph import get_agent_graph
from core.graph import GraphState
from core.metrics import (
    new_request_metrics,
    finalize_metrics,
    record_llm_usage,
)
from langchain_core.messages import HumanMessage, AIMessage

from memory.database import get_session as get_db_session
from memory.repository import (
    get_session,
    create_session,
    add_message,
    increment_message_count,
    update_session_title,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    session_id: str | None = Field(default=None, description="会话ID，不传则新建")
    message: str = Field(..., min_length=1, description="用户消息")


class ChatEvent:
    """SSE 事件类型常量"""

    INTENT = "intent"
    SEARCHING = "searching"
    TOKEN = "token"
    SOURCES = "sources"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    DONE = "done"
    ERROR = "error"

    @staticmethod
    def format(event_type: str, data: dict | str) -> str:
        if isinstance(data, str):
            data = {"content": data}
        return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/chat")
async def chat(req: ChatRequest, db: AsyncSession = Depends(get_db_session)):
    """流式对话接口 — SSE (Server-Sent Events)

    事件类型:
        intent    — 意图识别完成 {intent_type, confidence}
        searching — 正在检索知识库 / 调用工具
        token     — LLM 逐 token 输出 {content}
        sources   — RAG 引用来源
        tool_call — 工具调用信息
        tool_result — 工具执行结果
        done      — 流结束
        error     — 异常
    """
    req_id = uuid.uuid4().hex[:12]
    start_time = time.time()
    session_id = req.session_id or uuid.uuid4().hex[:16]

    # 确保会话存在
    session = await get_session(db, session_id)
    is_new = session is None
    if is_new:
        await create_session(db, session_id)
        session = await get_session(db, session_id)

    # 保存用户消息
    await add_message(db, session_id, "user", req.message)

    # 自动生成标题 (仅首条消息时)
    if is_new:
        title = req.message[:20] + ("..." if len(req.message) > 20 else "")
        await update_session_title(db, session_id, title)

    await increment_message_count(db, session_id)

    async def event_generator():
        graph = get_agent_graph()
        config_ = {"configurable": {"thread_id": session_id}}
        inputs: GraphState = {"messages": [HumanMessage(content=req.message)]}

        full_response_parts: list[str] = []
        intent_type = None
        metrics = new_request_metrics(request_id=req_id, session_id=session_id)
        node_start_times: dict[str, float] = {}
        current_user_llm_node: str | None = None  # 当前正在执行的用户可见 LLM 节点

        try:
            async for event in graph.astream_events(inputs, config_, version="v2"):
                kind = event["event"]
                name = event.get("name", "")

                # ── 节点开始 → 记录开始时间 ──
                if kind == "on_chain_start":
                    if name not in ("__start__", "RunnableSequence", ""):
                        node_start_times[name] = time.time()
                    if name in ("answer_generation", "chitchat_response", "clarification"):
                        current_user_llm_node = name
                    if name == "knowledge_retrieval":
                        yield ChatEvent.format(ChatEvent.SEARCHING, {"status": "检索知识库中..."})
                    elif name == "tool_execution":
                        yield ChatEvent.format(ChatEvent.SEARCHING, {"status": "执行工具中..."})

                # ── LLM Token ──
                elif kind == "on_chat_model_stream":
                    if current_user_llm_node:
                        chunk = event["data"]["chunk"]
                        if chunk.content:
                            full_response_parts.append(chunk.content)
                            yield ChatEvent.format(ChatEvent.TOKEN, chunk.content)
                        # 尝试提取 token 用量
                        try:
                            if hasattr(chunk, "response_metadata"):
                                record_llm_usage(chunk)
                        except Exception:
                            pass

                # ── 节点结束 → 记录耗时 ──
                elif kind == "on_chain_end":
                    if name in node_start_times:
                        elapsed = (time.time() - node_start_times[name]) * 1000
                        metrics.node_timings[name] = elapsed

                    if name in ("answer_generation", "chitchat_response", "clarification"):
                        current_user_llm_node = None

                    if name == "intent_analysis":
                        output = event["data"].get("output", {})
                        intent = output.get("intent", {})
                        if intent:
                            intent_type = intent.get("intent_type")
                            metrics.intent_type = intent_type or ""
                            yield ChatEvent.format(ChatEvent.INTENT, {
                                "intent_type": intent.get("intent_type"),
                                "confidence": intent.get("confidence"),
                            })
                            if intent_type == "action" and intent.get("target_tool"):
                                metrics.has_tool_call = True
                                yield ChatEvent.format(ChatEvent.TOOL_CALL, {
                                    "tool": intent["target_tool"],
                                    "params": intent.get("target_params"),
                                })

                    elif name == "knowledge_retrieval":
                        output = event["data"].get("output", {})
                        docs = output.get("retrieved_docs", [])
                        err = output.get("error")
                        if err:
                            logger.warning(f"知识检索异常: {err}")
                        if docs:
                            metrics.has_rag = True
                            logger.info(f"检索到 {len(docs)} 条结果")
                            sources = [
                                {"title": d.get("title", ""), "source": d.get("source", ""), "score": d.get("score", 0)}
                                for d in docs[:5]
                            ]
                            yield ChatEvent.format(ChatEvent.SOURCES, sources)
                        else:
                            logger.info("知识检索未找到结果")

                    elif name in ("answer_generation", "chitchat_response", "clarification"):
                        pass  # 流式 token 已在 on_chat_model_stream 中处理

                    elif name == "tool_execution":
                        output = event["data"].get("output", {})
                        # 确认提示 / 执行结果 → 作为 TOKEN 发送
                        resp = output.get("final_response", "")
                        if resp:
                            full_response_parts.append(resp)
                            yield ChatEvent.format(ChatEvent.TOKEN, resp)
                        # 待确认标记
                        pending = output.get("pending_confirmation")
                        if pending:
                            yield ChatEvent.format(ChatEvent.TOOL_CALL, {
                                "tool": pending.get("tool"),
                                "params": pending.get("params"),
                                "awaiting_confirmation": True,
                            })
                        # 执行结果
                        tool_result = output.get("tool_result", {})
                        if tool_result:
                            yield ChatEvent.format(ChatEvent.TOOL_RESULT, {
                                "success": tool_result.get("success", False),
                                "tool": tool_result.get("tool", ""),
                            })

            full_text = "".join(full_response_parts)
            if full_text:
                await add_message(db, session_id, "assistant", full_text, intent_type=intent_type)
                await increment_message_count(db, session_id)

            yield ChatEvent.format(ChatEvent.DONE, {"session_id": session_id})

        except Exception as e:
            logger.exception("Chat stream error")
            metrics.error = str(e)
            yield ChatEvent.format(ChatEvent.ERROR, {"message": str(e)})

        finally:
            metrics.total_elapsed_ms = (time.time() - start_time) * 1000
            finalize_metrics(metrics)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "Content-Type": "text/event-stream; charset=utf-8",
        },
    )


@router.post("/chat/sync")
async def chat_sync(req: ChatRequest, db: AsyncSession = Depends(get_db_session)):
    """同步对话接口 — 返回完整结果 (调试用)"""
    from core.graph import run_agent

    session_id = req.session_id or uuid.uuid4().hex[:16]

    session = await get_session(db, session_id)
    if session is None:
        await create_session(db, session_id)

    await add_message(db, session_id, "user", req.message)
    await increment_message_count(db, session_id)

    result = await run_agent(req.message, session_id)
    reply = result.get("final_response", "")
    intent = result.get("intent", {})

    if reply:
        await add_message(
            db, session_id, "assistant", reply,
            intent_type=intent.get("intent_type") if isinstance(intent, dict) else None,
            metadata={"sources": result.get("retrieved_docs", []), "tool_result": result.get("tool_result")},
        )
        await increment_message_count(db, session_id)

    return {
        "session_id": session_id,
        "reply": reply,
        "intent": intent,
        "sources": result.get("retrieved_docs", []),
        "tool_result": result.get("tool_result"),
    }
