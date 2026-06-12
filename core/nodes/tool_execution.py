"""工具执行节点 — 调用工具并格式化结果"""

from core.state import AgentState
from tools.registry import ToolRegistry
from tools import init_tools


async def tool_execution_node(state: AgentState) -> dict:
    """
    工具执行节点:
    1. 从 intent 获取 target_tool 和 target_params
    2. 检查是否需要确认 (require_confirmation)
    3. 调用 ToolRegistry 执行
    4. 格式化结果输出
    """
    if not isinstance(state, AgentState):
        state = AgentState(state)

    # 确保工具已注册
    init_tools()

    intent = state.intent

    if intent is None or not intent.target_tool:
        return {
            "final_response": "无法确定要执行的操作，请重新描述您的需求。",
            "error": "no_intent_or_tool",
        }

    tool_name = intent.target_tool
    params = intent.target_params or {}
    registry = ToolRegistry()

    tool = registry.get(tool_name)
    if tool is None:
        available = [t.name for t in registry.list_all()]
        return {
            "final_response": f"工具 [{tool_name}] 暂未支持。\n当前可用工具: {', '.join(available)}",
            "error": "tool_not_found",
        }

    # ── 参数完整性校验 ──
    required = set(tool.parameters_schema.get("required", []))
    missing = [k for k in required if params.get(k) is None]
    if missing:
        missing_desc = ", ".join(missing)
        return {
            "final_response": (
                f"执行 **{tool_name}** 还缺少以下信息:\n"
                + "\n".join(f"  - {k}" for k in missing)
                + f"\n\n请补充后重新告诉我。"
            ),
            "error": f"missing_required_params: {missing_desc}",
            "pending_confirmation": {
                "tool": tool_name,
                "params": params,  # 保留已填参数
                "collecting_params": True,
                "missing": missing,
            },
        }

    # ── 确认机制 ──
    # 需要确认且尚未确认 → 返回确认提示
    # collecting_params 不算已确认: 参数补全阶段收集的是缺失参数, 不是确认操作
    # 过期 pending (不同 tool) 等同于没有 pending
    pending = state.get("pending_confirmation")
    is_collecting = bool(pending and pending.get("collecting_params"))
    is_same_tool = pending and pending.get("tool") == tool_name
    if tool.require_confirmation and (not is_same_tool or is_collecting):
        return {
            "final_response": (
                f"即将执行 **{tool.description}**\n"
                f"参数: {_format_params(params)}\n\n"
                f"请回复「确认」或「是」来执行，回复「取消」放弃操作。"
            ),
            "pending_confirmation": {
                "tool": tool_name,
                "params": params,
            },
        }

    # 已确认或无需确认 → 执行
    result = await registry.execute(tool_name, params)

    if result.success:
        response_text = result.message
        if result.data:
            response_text += "\n" + _format_result_data(tool_name, result.data)
        return {
            "tool_result": {
                "tool": tool_name,
                "params": params,
                "data": result.data,
                "success": True,
            },
            "final_response": response_text,
            "pending_confirmation": None,  # 清除
        }
    else:
        return {
            "tool_result": {
                "tool": tool_name,
                "params": params,
                "error": result.error,
                "success": False,
            },
            "final_response": f"执行失败: {result.error}",
            "error": result.error,
            "pending_confirmation": None,  # 清除，避免下一轮误判
        }


def _format_params(params: dict) -> str:
    """格式化参数展示"""
    lines = [f"  - {k}: {v}" for k, v in params.items()]
    return "\n".join(lines)


def _format_result_data(tool_name: str, data: dict) -> str:
    """按工具类型格式化结果数据"""
    message = data.get("message", "")

    if tool_name == "search_contact" and data.get("contact"):
        c = data["contact"]
        return (
            f"**{c.get('name', '')}**\n"
            f"  部门: {c.get('department', '')}\n"
            f"  职位: {c.get('position', '')}\n"
            f"  电话: {c.get('phone', '')}\n"
            f"  邮箱: {c.get('email', '')}"
        )

    if tool_name == "book_meeting_room":
        return (
            f"**会议室预订成功**\n"
            f"  会议室: {data.get('room', '')}\n"
            f"  日期: {data.get('date', '')}\n"
            f"  时间: {data.get('start_time', '')} - {data.get('end_time', '')}\n"
            f"  主题: {data.get('topic', '')}\n"
            + (f"  参会人: {data.get('attendees', '')}" if data.get('attendees') else "")
        )

    if tool_name == "query_calendar" and data.get("events"):
        events = data["events"]
        lines = [f"**{data.get('date', '')}** 共 {data.get('count', 0)} 个日程:\n"]
        for e in events:
            loc = f" ({e['location']})" if e.get("location") else ""
            lines.append(f"  [{e['time']}] {e['title']}{loc}")
        return "\n".join(lines)

    return message
