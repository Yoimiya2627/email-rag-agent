"""Shared registry for email agent tools.

The registry is intentionally metadata-first: tool implementations stay in
``agents.tools`` so existing tests and local function-calling behavior remain
stable.  This module turns the same metadata into OpenAI-style tool schemas
today, and MCP tool registrations in the next phase.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any]
    function_name: str
    output_schema: Dict[str, Any] | None = None
    risk_level: str = "low"
    requires_approval: bool = False

    def as_openai_tool(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


TOOL_REGISTRY: Dict[str, ToolSpec] = {
    "search_emails": ToolSpec(
        name="search_emails",
        function_name="search_emails",
        description=(
            "在邮件库中按语义+关键词混合检索邮件，可选按发件人、相对日期、标签过滤；"
            "适合查找有哪些相关邮件、列出要点、了解或回答某事项进展/状态及查证具体问题。"
            "建议默认不传 limit 或使用 limit<=5（过大易被输出预算截断，确需更多再用 next_cursor 分页）。"
            "返回固定候选快照的分页 items、next_cursor 和覆盖范围；耗尽候选不代表全邮箱。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索查询（自然语言或关键词）"},
                "sender": {"type": "string", "description": "发件人过滤关键词，可选"},
                "date_hint": {
                    "type": "string",
                    "description": (
                        "时间过滤，可选（不限时间请省略或留空 \"\"）。支持：今天/昨天/前天/本周/上周/本月/上月/"
                        "本季度/上季度/今年/去年/最近、最近N天/近N天/过去N天/last N days/past N days/Nd(1-365)、"
                        "最近一周/past week、最近N周/last N weeks/past N weeks(1-52)、最近一个月/past month、"
                        "YYYY(1970-2100)、YYYY-MM、YYYY-MM-DD 或 YYYY-MM-DD..YYYY-MM-DD（也支持至/到/to/~/—/ - ）"
                    ),
                },
                "labels": {
                    "type": ["array", "null"],
                    "items": {"type": "string"},
                    "description": "标签过滤列表，可选；null 表示不按标签过滤",
                },
                "cursor": {
                    "type": ["string", "null"],
                    "maxLength": 180,
                    "description": "上一页 next_cursor，可选；仅在保持完全相同的 query 和过滤条件续页时传入，更换关键词或任意过滤条件必须省略",
                },
                "limit": {
                    "type": ["integer", "null"],
                    "minimum": 1,
                    "maximum": 50,
                    "description": "返回结果数上限，可选（1–50）；建议默认省略（null）或设 limit<=5，需要更多结果时用 next_cursor 分页",
                },
            },
            "required": ["query"],
        },
    ),
    "get_email": ToolSpec(
        name="get_email",
        function_name="get_email",
        description="按 email_id 和可选 chunk_id 分页读取索引文本；未读尾部按 next_start 续读并传 source_version；不是原始 MIME 或附件内容。",
        parameters={
            "type": "object",
            "properties": {
                "email_id": {"type": "string", "description": "邮件 id（来自 search_emails 结果）"},
                "chunk_id": {"type": ["string", "null"], "maxLength": 500, "description": "准确的引用片段 ID；不传时按邮件索引正文分页"},
                "start": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 100000000,
                    "description": "当前正文/片段字符起点：首次读取传 0，仅当上一次 get_email 返回 has_more=true 时传其 next_start；切勿传入 get_tool_result 的偏移量",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 4000, "description": "本页字符上限，默认 1200"},
                "source_version": {"type": ["string", "null"], "maxLength": 500, "description": "上一页或引用版本；变更时明确失败"},
                "source_sha256": {"type": ["string", "null"], "maxLength": 64, "description": "已知的原索引正文 hash，用于版本核验"},
            },
            "required": ["email_id"],
        },
    ),
    "get_thread": ToolSpec(
        name="get_thread", function_name="get_thread",
        description=(
            "按 thread_id 分页查看当前索引中的线程元数据列表（不含正文），展示顺序和回复关系。"
            "不可直接加方括号 # 引用；如需引用正文事实或核对冲突，先调用 get_email 读取正文（日期最新不自动代表结论有效）。"
        ),
        parameters={"type": "object", "properties": {
            "thread_id": {"type": "string", "description": "来自邮件读取结果的 thread_id"},
            "start": {
                "type": "integer",
                "minimum": 0,
                "maximum": 100000000,
                "description": "列表起始位置：首次传 0，仅在 has_more=true 时传上一次 get_thread 返回的 next_start",
            },
            "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            "source_version": {"type": ["string", "null"], "maxLength": 500},
        }, "required": ["thread_id"]},
    ),
    "summarize_emails": ToolSpec(
        name="summarize_emails",
        function_name="summarize_emails",
        description=(
            "检索与某主题相关的多封邮件并生成结构化综合摘要；"
            "适合明确要求跨多封邮件综合总结、归纳主题或汇总待办/风险/阻塞时调用"
            "（若只是查找有哪些邮件、列要点或了解具体进展/状态，应先调用 search_emails）。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "要摘要的主题或问题"},
            },
            "required": ["query"],
        },
    ),
    "draft_reply": ToolSpec(
        name="draft_reply",
        function_name="draft_reply",
        description="生成可修改的回信文本，不发送，也不写入外部邮箱。已知具体邮件时传 email_id；否则传 query 检索目标邮件。",
        parameters={
            "type": "object",
            "properties": {
                "instruction": {"type": "string", "description": "回信要求，如 '礼貌拒绝' '确认参会'"},
                "email_id": {"type": "string", "description": "要回复的邮件 id（来自 search_emails 结果），可选"},
                "query": {"type": "string", "description": "不知道 email_id 时，用于检索目标邮件的描述，可选"},
            },
            "required": ["instruction"],
        },
        risk_level="medium",
    ),
    "send_email": ToolSpec(
        name="send_email",
        function_name="send_email",
        description=(
            "高风险人工审批申请工具：既用于申请发送邮件，也用于申请审批后创建 Gmail 草稿。"
            "本工具绝不直接发送邮件，只会创建 pending_approval 待审批单并返回 approval_id，"
            "由人工确认后才执行（后端为 Gmail provider 时审批通过仅创建草稿，不直接发信）。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "to": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "收件人邮箱列表",
                },
                "subject": {"type": "string", "description": "邮件主题"},
                "body": {"type": "string", "description": "邮件正文"},
                "rationale": {
                    "type": "string",
                    "description": "说明发起申请的原因、依据邮件及需人工核对的要点，供人工审批时查看",
                },
            },
            "required": ["to", "subject", "body", "rationale"],
        },
        risk_level="high",
        requires_approval=True,
    ),
    "email_stats": ToolSpec(
        name="email_stats",
        function_name="email_stats",
        description=(
            "对当前索引或明确筛选范围/email_ids 作确定性统计；返回总量 total_emails、Top5 发件人 top5_senders、"
            "标签分布 label_distribution、最近 30 个活跃日每日邮件量 daily_counts 及覆盖范围。"
            "统计整体邮箱或每日趋势时直接传空对象 {}（不要臆造 date_hint）。"
            "统计只覆盖当前索引，不能推断全部邮箱或未回复业务状态。"
        ),
        parameters={"type": "object", "properties": {
            "sender": {"type": "string", "description": "明确的发件人范围"},
            "date_hint": {"type": "string", "description": "可选，不限时间请省略或留空 \"\"；支持同 search_emails 的日历关键词、相对天数/周数或 ISO 日期/区间"},
            "labels": {"type": ["array", "null"], "items": {"type": "string"}, "description": "需要全部满足的标签"},
            "email_ids": {"type": ["array", "null"], "items": {"type": "string"}, "description": "可选，已选邮件 ID；不传则对全部符合过滤的索引邮件计算"},
        }, "additionalProperties": False},
    ),
}


TOOL_REGISTRY.update({
    "search_history": ToolSpec(name="search_history", function_name="search_history",
        description="只读检索当前可信会话历史；历史助手陈述不是已验证邮件证据；无可信会话时不可用。",
        parameters={"type":"object", "properties":{"query":{"type":"string"}, "limit":{"type":"integer","minimum":1,"maximum":10}}, "required":["query"]}),
    "get_turn": ToolSpec(name="get_turn", function_name="get_turn",
        description="按 turn_id 分页回读当前会话用户原话或历史答复；保留失败/完成状态，不授予邮件证据或操作权限。",
        parameters={"type":"object", "properties":{"turn_id":{"type":"string"}, "field":{"type":"string","enum":["query","answer"]}, "offset":{"type":"integer","minimum":0,"maximum":100000000}, "limit":{"type":"integer","minimum":1,"maximum":4000}}, "required":["turn_id"]}),
    "get_tool_result": ToolSpec(name="get_tool_result", function_name="get_tool_result",
        description="分页回读本次运行的不可变工具结果 JSON 文本快照；不是新邮件证据，引用原邮件需 get_email 重新核对版本。",
        parameters={"type":"object", "properties":{"result_id":{"type":"string"}, "start":{"type":"integer","minimum":0,"maximum":100000000}, "limit":{"type":"integer","minimum":1,"maximum":4000}}, "required":["result_id"]}),
})


# These constraints are enforced by the dispatcher as well as shown to models.
for _spec in TOOL_REGISTRY.values():
    _spec.parameters["additionalProperties"] = False
    for _name, _parameter in _spec.parameters.get("properties", {}).items():
        if _parameter.get("type") == "string":
            _parameter["maxLength"] = 20000 if _name == "body" else 4000
            if _name in _spec.parameters.get("required", []):
                _parameter["minLength"] = 1
        elif _parameter.get("type") == "array" or "array" in _parameter.get("type", []):
            _parameter["maxItems"] = 50
            _parameter["items"].update({"minLength": 1, "maxLength": 320})
            if _name == "to":
                _parameter["minItems"] = 1


def openai_tool_schemas() -> list[dict]:
    """Return OpenAI/DeepSeek-compatible tool schemas."""
    return [spec.as_openai_tool() for spec in TOOL_REGISTRY.values()]


def tool_dispatch() -> dict[str, Callable[..., Any]]:
    """Resolve registry entries to the local Python implementations."""
    from agents import tools as tools_mod

    return {
        name: getattr(tools_mod, spec.function_name)
        for name, spec in TOOL_REGISTRY.items()
    }
