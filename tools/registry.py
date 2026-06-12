"""工具注册中心 — 单例模式，管理所有可用工具"""

import json
from typing import Any

from tools.base import ToolDefinition, ToolResult


class ToolRegistry:
    """工具注册中心 (单例)

    用法:
        registry = ToolRegistry()
        registry.register(ToolDefinition(name="send_email", ...))
        result = await registry.execute("send_email", {"to": "...", ...})
        prompt = registry.list_tools_prompt()  # 注入意图识别 prompt
    """

    _instance: "ToolRegistry | None" = None

    def __new__(cls) -> "ToolRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._tools: dict[str, ToolDefinition] = {}
        return cls._instance

    # ── 注册 / 注销 ─────────────────────────────────────

    def register(self, tool: ToolDefinition) -> None:
        """注册一个工具 (同名会覆盖)"""
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> bool:
        """注销工具，返回是否存在"""
        return self._tools.pop(name, None) is not None

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def list_all(self) -> list[ToolDefinition]:
        return list(self._tools.values())

    def list_by_tag(self, tag: str) -> list[ToolDefinition]:
        return [t for t in self._tools.values() if tag in t.tags]

    # ── 为 LLM 生成工具说明 ──────────────────────────────

    def list_tools_prompt(self) -> str:
        """生成可用工具列表文本，嵌入 intent_analysis system prompt 中"""
        if not self._tools:
            return "暂无可用工具"

        lines = []
        for tool in self._tools.values():
            required = tool.parameters_schema.get("required", [])
            props = tool.parameters_schema.get("properties", {})
            param_desc = ", ".join(
                f"{k}({v.get('description', '')})" for k, v in props.items()
            )
            lines.append(
                f"- **{tool.name}**: {tool.description}\n"
                f"  参数: {param_desc or '无'}\n"
                f"  必填: {', '.join(required) if required else '无'}\n"
                f"  标签: {', '.join(tool.tags) if tool.tags else '无'}"
            )
        return "\n".join(lines)

    # ── 执行 ────────────────────────────────────────────

    async def execute(self, name: str, params: dict[str, Any]) -> ToolResult:
        """执行工具，带参数校验和异常捕获"""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                tool_name=name,
                success=False,
                error=f"工具不存在: {name}",
                message=f"可用工具: {list(self._tools.keys())}",
            )

        # 校验必填参数
        required = set(tool.parameters_schema.get("required", []))
        provided = set(params.keys())
        missing = required - provided
        if missing:
            return ToolResult(
                tool_name=name,
                success=False,
                error=f"缺少必填参数: {missing}",
                message=f"工具 [{name}] 需要参数: {required}",
            )

        try:
            data = await tool.func(**params)
            return ToolResult(
                tool_name=name,
                success=True,
                data=data,
                message=data.get("message", f"工具 [{name}] 执行成功"),
            )
        except Exception as e:
            return ToolResult(
                tool_name=name,
                success=False,
                error=str(e),
                message=f"工具 [{name}] 执行失败: {e}",
            )

    # ── 重置 ────────────────────────────────────────────

    def clear(self):
        """清空所有注册工具 (测试用)"""
        self._tools.clear()

    @classmethod
    def reset_instance(cls):
        """重置单例 (测试用)"""
        cls._instance = None
