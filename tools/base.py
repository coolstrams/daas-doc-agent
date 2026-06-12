"""工具定义基类"""

from typing import Any, Callable, Awaitable
from pydantic import BaseModel, Field


class ToolDefinition(BaseModel):
    """单个工具的定义"""

    name: str = Field(description="工具唯一标识，如 send_email")
    description: str = Field(description="工具功能描述，供 LLM 判断何时调用")
    parameters_schema: dict[str, Any] = Field(
        description="参数 JSON Schema，如 {'type': 'object', 'properties': {...}, 'required': [...]}"
    )
    func: Callable[..., Awaitable[dict[str, Any]]] = Field(
        exclude=True,  # 不参与序列化
        description="异步执行函数，接收 **kwargs，返回 result dict",
    )
    require_confirmation: bool = Field(
        default=False,
        description="是否需要用户确认后才执行",
    )
    tags: list[str] = Field(
        default_factory=list,
        description="分类标签: email, contact, calendar, ...",
    )

    class Config:
        arbitrary_types_allowed = True


class ToolResult(BaseModel):
    """工具执行结果"""

    tool_name: str
    success: bool
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    message: str = ""
