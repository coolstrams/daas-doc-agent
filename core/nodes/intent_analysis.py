"""意图识别节点 — 分析用户输入，输出意图分类"""

import json
import logging
import re

from langchain_core.messages import HumanMessage
from core.config import config
from core.retry import retry_async
from core.state import AgentState, Intent
from llm.factory import create_intent_model
from tools.registry import ToolRegistry
from tools import init_tools

logger = logging.getLogger(__name__)


def _parse_intent_json(raw: str) -> dict:
    """从 LLM 响应中提取 JSON"""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    match = re.search(r"\{[\s\S]*\}", raw)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return {
        "intent_type": "unclear",
        "confidence": 0.0,
        "entities": {},
        "clarification_needed": "无法解析意图，请重新描述您的需求。",
    }


async def _extract_params_from_message(
    llm,
    current_input: str,
    tool_name: str,
    existing_params: dict,
    missing_keys: list[str],
) -> dict:
    """从用户消息中提取工具参数（用于参数补全场景）"""
    missing_keys_str = ", ".join(missing_keys)
    prompt = f"""从用户消息中提取缺失的参数值。

工具: {tool_name}
缺失参数: {missing_keys_str}
已填参数: {existing_params or '(无)'}
用户消息: {current_input}

重要: 参数名必须与上面「缺失参数」中列出的完全一致，不要改名。
输出纯 JSON（不要 markdown 代码块）:
{{"target_params": {{"{missing_keys[0]}": "从消息提取的第一个值"}}}}"""

    try:
        response = await retry_async(llm.ainvoke, [HumanMessage(content=prompt)])
        raw = response.content if hasattr(response, "content") else str(response)
        result = _parse_intent_json(raw.strip())
        extracted = result.get("target_params", {})
        # 只合并 missing_keys 中存在的参数
        merged_params = dict(existing_params)
        for k in missing_keys:
            if k in extracted and extracted[k] is not None:
                merged_params[k] = extracted[k]
        logger.info(f"extract_params: input_keys={list(extracted.keys())}, merged={merged_params}")
        return {
            "intent_type": "action",
            "confidence": 0.9,
            "target_tool": tool_name,
            "target_params": merged_params,
        }
    except Exception as e:
        logger.error(f"参数提取失败: {e}")
        return {
            "intent_type": "action",
            "confidence": 0.5,
            "target_tool": tool_name,
            "target_params": dict(existing_params),
        }


async def intent_analysis_node(state: AgentState) -> dict:
    """意图分析节点 — 三级管道:

    1. 确认/取消/补参数 (pending 状态优先)
    2. intent_examples 库匹配 action 意图
    3. enterprise_knowledge 知识库检索 → qa
    4. 都不匹配 → chitchat 兜底
    """
    if not isinstance(state, AgentState):
        state = AgentState(state)

    messages = state.messages
    current_input = messages[-1].content if messages else ""

    # ════════════════════════════════════════════════════════
    # 1. pending 状态处理: 确认 / 取消 / 补参数
    # ════════════════════════════════════════════════════════
    pending = state.get("pending_confirmation")

    if pending and current_input:
        is_confirm = _is_confirmation(current_input)
        is_cancel = _is_cancellation(current_input)
        logger.info(
            f"pending 状态检测: has_pending=True, "
            f"is_confirm={is_confirm}, is_cancel={is_cancel}, "
            f"collecting_params={pending.get('collecting_params', False)}, "
            f"tool={pending.get('tool', '?')}, "
            f"input={current_input[:50]}"
        )
        if is_confirm:
            return {
                "intent": Intent.from_dict({
                    "intent_type": "action",
                    "confidence": 1.0,
                    "entities": {},
                    "target_tool": pending["tool"],
                    "target_params": pending["params"],
                }).to_dict(),
                "clarification_count": state.clarification_count,
            }
        if is_cancel:
            return {
                "intent": Intent.from_dict({
                    "intent_type": "chitchat",
                    "confidence": 1.0,
                    "entities": {},
                }).to_dict(),
                "final_response": "已取消操作。还有什么可以帮您的吗？",
                "pending_confirmation": None,
                "clarification_count": state.clarification_count,
            }

        if pending.get("collecting_params"):
            result = await _extract_params_from_message(
                llm=create_intent_model(),
                current_input=current_input,
                tool_name=pending["tool"],
                existing_params=pending.get("params", {}),
                missing_keys=pending.get("missing", []),
            )
            return {
                "intent": Intent.from_dict(result).to_dict(),
                "clarification_count": state.clarification_count,
            }

    if not current_input:
        return {
            "intent": Intent.from_dict({
                "intent_type": "chitchat",
                "confidence": 0.0,
                "entities": {},
            }).to_dict(),
            "clarification_count": state.clarification_count,
        }

    # ════════════════════════════════════════════════════════
    # 2. intent_examples 库匹配 — 只看 action
    # ════════════════════════════════════════════════════════
    if len(current_input) >= 2:
        try:
            from knowledge.intent_store import get_intent_store
            store = get_intent_store()
            matches = await store.search(current_input, top_k=3)

            if matches and matches[0]["similarity"] >= config.INTENT_MATCH_THRESHOLD:
                best = matches[0]
                if best["intent_type"] == "action" and best.get("target_tool"):
                    logger.info(
                        f"action 库命中: sim={best['similarity']:.3f} "
                        f"→ {best['target_tool']}"
                    )
                    return {
                        "intent": Intent.from_dict({
                            "intent_type": "action",
                            "confidence": best["confidence"],
                            "entities": best["entities"],
                            "target_tool": best["target_tool"],
                            "target_params": {},  # 丢弃示例参数
                        }).to_dict(),
                        "clarification_count": state.clarification_count,
                    }
        except Exception:
            logger.debug("意图库检索异常", exc_info=True)

    # ════════════════════════════════════════════════════════
    # 3. enterprise_knowledge 知识库检索 → qa
    # ════════════════════════════════════════════════════════
    try:
        from knowledge.embedder import EmbeddingPipeline
        pipeline = EmbeddingPipeline()
        docs = await pipeline.search(query=current_input, top_k=5)

        if docs and docs[0].get("score", 0) >= config.KB_MATCH_THRESHOLD:
            logger.info(
                f"KB 命中: top_score={docs[0]['score']:.3f} "
                f"→ qa ({len(docs)} 条结果)"
            )
            return {
                "intent": Intent.from_dict({
                    "intent_type": "qa",
                    "confidence": docs[0]["score"],
                    "entities": {"keywords": [], "topic": current_input},
                }).to_dict(),
                "retrieved_docs": docs,
                "clarification_count": state.clarification_count,
            }

        if docs:
            logger.debug(f"KB 未达阈值: top_score={docs[0]['score']:.3f} < {config.KB_MATCH_THRESHOLD}")
    except Exception:
        logger.debug("知识库检索异常", exc_info=True)

    # ════════════════════════════════════════════════════════
    # 4. 兜底: chitchat → 直接 LLM 对话
    # ════════════════════════════════════════════════════════
    logger.info(f"无匹配 → chitchat (query={current_input[:40]}...)")
    return {
        "intent": Intent.from_dict({
            "intent_type": "chitchat",
            "confidence": 0.0,
            "entities": {},
        }).to_dict(),
        "clarification_count": state.clarification_count,
    }


# ── 确认/取消检测 ───────────────────────────────────────────

_CONFIRM_KEYWORDS = {"确认", "是", "好的", "可以", "行", "ok", "yes", "y", "对", "好", "执行", "是的", "没错", "对的", "可以啊", "行的", "好的好的", "同意"}
_CANCEL_KEYWORDS = {"取消", "不", "否", "算了", "别", "no", "n", "cancel", "不要", "不用", "不做了", "不了", "别了"}


def _is_confirmation(text: str) -> bool:
    """检测是否为确认意图 — 避免单字误匹配，排除否定前缀"""
    text_lower = text.strip().lower()
    # 否定前缀修饰的确认词 → 不是确认
    if _has_negation_prefix(text_lower):
        return False
    multi_char = {"确认", "好的", "可以", "是的", "没错", "对的", "可以啊", "行的", "好的好的", "同意"}
    english_multi = {"ok", "yes"}
    single_char = {"是", "行", "好", "对", "y"}
    if any(kw in text_lower for kw in multi_char):
        return True
    # 英文关键词需边界匹配，避免 "yes" 匹配 "eyes"
    if any(_word_match(kw, text_lower) for kw in english_multi):
        return True
    # 单字仅在输入很短（≤4字）时算确认，避免误匹配长文本中的单字
    if len(text_lower) <= 4:
        return any(kw in text_lower for kw in single_char)
    return False


def _is_cancellation(text: str) -> bool:
    """检测是否为取消意图 — 避免单字误匹配，排除否定前缀"""
    text_lower = text.strip().lower()
    multi_char = {"取消", "算了", "不要", "不用", "不做了", "不了", "cancel", "别了"}
    english_multi = {"no"}
    single_char = {"不", "否", "别", "n"}
    if any(kw in text_lower for kw in multi_char):
        return True
    # 英文关键词需边界匹配，避免 "no" 匹配 "know" 或 "nothing"
    if any(_word_match(kw, text_lower) for kw in english_multi):
        return True
    if len(text_lower) <= 4:
        return any(kw in text_lower for kw in single_char)
    return False


def _has_negation_prefix(text: str) -> bool:
    """检测文本是否被否定前缀修饰 (如 不可以, 不太好)"""
    negated_phrases = {"不可以", "不行", "不好", "不对", "不用", "别做", "不能", "不要", "没确认"}
    return any(n in text for n in negated_phrases)


def _word_match(word: str, text: str) -> bool:
    """检查 word 是否作为独立词出现在 text 中 (英文关键词用)"""
    import re
    return bool(re.search(rf"\b{re.escape(word)}\b", text))
