"""Pure retrieval scope shared by vector, lexical and defensive post-filtering."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import re
from typing import Any


LABEL_REQUEST_RE = re.compile(
    r"标签|标记|标为|标有|分类|类别|星标|标星|\b(?:labels?|labelled|labeled|tags?|tagged|categories|category|categorized|categorised)\b",
    re.IGNORECASE,
)

# Curated brand / product / platform -> canonical RFC From header match tokens.
# Used ONLY for non-address, non-domain brand tokens; explicit email addresses,
# domains, and person names remain strictly fail-closed.
_BRAND_SENDER_ALIASES: dict[str, tuple[str, ...]] = {
    "app store": ("app store", "appstore", "apple", "itunes"),
    "appstore": ("appstore", "app store", "apple", "itunes"),
    "apple store": ("apple store", "apple", "app store", "appstore", "itunes"),
    "apple pay": ("apple pay", "apple", "app store", "itunes"),
    "apple": ("apple", "app store", "appstore", "itunes"),
    "icloud": ("icloud", "apple", "itunes", "app store"),
    "itunes": ("itunes", "apple", "app store"),
    "苹果": ("苹果", "apple", "app store", "appstore", "itunes"),
    "苹果商店": ("苹果商店", "apple", "app store", "appstore", "itunes"),
    "苹果应用商店": ("苹果应用商店", "apple", "app store", "appstore", "itunes"),
    "chatgpt": ("chatgpt", "openai"),
    "openai": ("openai", "chatgpt"),
    "微信": ("微信", "wechat", "weixin", "tencent", "tenpay"),
    "微信支付": ("微信支付", "微信", "wechat", "weixin", "tencent", "tenpay"),
    "wechat": ("wechat", "weixin", "微信", "tencent", "tenpay"),
    "wechat pay": ("wechat pay", "wechat", "weixin", "微信", "tencent", "tenpay"),
    "支付宝": ("支付宝", "alipay", "antgroup", "alibaba"),
    "alipay": ("alipay", "支付宝", "antgroup", "alibaba"),
    "淘宝": ("淘宝", "taobao", "tmall", "alibaba"),
    "天猫": ("天猫", "tmall", "taobao", "alibaba"),
    "taobao": ("taobao", "淘宝", "tmall", "alibaba"),
    "tmall": ("tmall", "天猫", "taobao", "alibaba"),
    "京东": ("京东", "jd.com", "jingdong"),
    "jingdong": ("jingdong", "京东", "jd.com"),
    "拼多多": ("拼多多", "pinduoduo"),
    "滴滴": ("滴滴", "didi", "didiglobal", "xiaojukeji"),
    "didi": ("didi", "滴滴", "didiglobal", "xiaojukeji"),
    "美团": ("美团", "meituan"),
    "meituan": ("meituan", "美团"),
    "steam": ("steam", "steampowered", "valve"),
    "github": ("github",),
    "gitlab": ("gitlab",),
    "youtube": ("youtube", "google"),
    "gmail": ("gmail", "google"),
    "google play": ("google play", "googleplay", "google"),
    "google cloud": ("google cloud", "google"),
    "谷歌": ("谷歌", "google"),
    "aws": ("aws", "amazonaws", "amazon"),
    "amazon web services": ("amazon web services", "aws", "amazonaws", "amazon"),
    "亚马逊": ("亚马逊", "amazon", "amazonaws"),
    "azure": ("azure", "microsoft"),
    "xbox": ("xbox", "microsoft"),
    "outlook": ("outlook", "microsoft"),
    "office 365": ("office 365", "microsoft"),
    "microsoft 365": ("microsoft 365", "microsoft"),
    "微软": ("微软", "microsoft", "azure", "xbox"),
    "claude": ("claude", "anthropic"),
    "anthropic": ("anthropic", "claude"),
    "cursor": ("cursor", "anysphere"),
    "notion": ("notion", "makenotion"),
    "slack": ("slack",),
    "zoom": ("zoom",),
    "spotify": ("spotify",),
    "netflix": ("netflix",),
    "paypal": ("paypal", "贝宝"),
    "贝宝": ("贝宝", "paypal"),
    "stripe": ("stripe",),
    "linkedin": ("linkedin", "领英"),
    "领英": ("领英", "linkedin"),
    "bilibili": ("bilibili", "哔哩哔哩", "b站"),
    "哔哩哔哩": ("哔哩哔哩", "bilibili", "b站"),
    "b站": ("b站", "bilibili", "哔哩哔哩"),
    "网易": ("网易", "netease", "service.netease.com"),
    "网易云音乐": ("网易云音乐", "music.163.com", "netease"),
    "腾讯": ("腾讯", "tencent", "service.qq.com"),
    "阿里云": ("阿里云", "aliyun", "alibabacloud", "alibaba"),
    "腾讯云": ("腾讯云", "tencent", "qcloud"),
    "华为": ("华为", "huawei"),
    "华为云": ("华为云", "huawei", "huaweicloud"),
    "飞书": ("飞书", "feishu", "larksuite", "bytedance"),
    "抖音": ("抖音", "douyin", "bytedance"),
    "字节跳动": ("字节跳动", "bytedance", "feishu", "larksuite"),
    "playstation": ("playstation", "sony"),
    "psn": ("psn", "playstation", "sony"),
    "nintendo": ("nintendo", "任天堂"),
    "任天堂": ("任天堂", "nintendo"),
    "招商银行": ("招商银行", "招行", "cmbchina"),
    "招行": ("招行", "招商银行", "cmbchina"),
    "工商银行": ("工商银行", "工行", "icbc"),
    "工行": ("工行", "工商银行", "icbc"),
    "建设银行": ("建设银行", "建行", "ccb.com"),
    "建行": ("建行", "建设银行", "ccb.com"),
    "农业银行": ("农业银行", "农行", "abchina"),
    "农行": ("农行", "农业银行", "abchina"),
    "中国银行": ("中国银行", "中行", "bankofchina", "boc.cn"),
    "中行": ("中行", "中国银行", "bankofchina", "boc.cn"),
    "顺丰": ("顺丰", "sf-express"),
}

# Unambiguous brand keys safe to detect in free-text queries (excluding common
# nouns such as "苹果" alone which could refer to the fruit).
_BRAND_QUERY_KEYS: tuple[str, ...] = tuple(
    sorted(
        (key for key in _BRAND_SENDER_ALIASES if key not in {"苹果", "apple", "psn", "招行", "工行", "建行", "农行", "中行"}),
        key=len,
        reverse=True,
    )
)

_BRAND_QUERY_ENRICHMENT: dict[str, tuple[str, ...]] = {
    "app store": ("apple",),
    "appstore": ("apple",),
    "apple store": ("apple",),
    "apple pay": ("apple",),
    "icloud": ("apple",),
    "itunes": ("apple",),
    "苹果商店": ("apple", "app store"),
    "苹果应用商店": ("apple", "app store"),
    "chatgpt": ("openai",),
    "微信": ("wechat", "tencent"),
    "微信支付": ("wechat", "tencent"),
    "支付宝": ("alipay",),
    "淘宝": ("taobao",),
    "天猫": ("tmall",),
    "滴滴": ("didi",),
    "美团": ("meituan",),
    "京东": ("jingdong",),
    "哔哩哔哩": ("bilibili",),
    "b站": ("bilibili",),
    "谷歌": ("google",),
    "google play": ("google",),
    "google cloud": ("google",),
    "youtube": ("google",),
    "aws": ("amazon",),
    "amazon web services": ("amazon", "aws"),
    "亚马逊": ("amazon",),
    "微软": ("microsoft",),
    "azure": ("microsoft",),
    "xbox": ("microsoft",),
    "office 365": ("microsoft",),
    "microsoft 365": ("microsoft",),
    "claude": ("anthropic",),
    "cursor": ("anysphere",),
    "notion": ("makenotion",),
    "playstation": ("sony",),
    "任天堂": ("nintendo",),
    "飞书": ("feishu", "larksuite"),
    "招商银行": ("cmbchina",),
    "工商银行": ("icbc",),
    "顺丰": ("sf-express",),
}

_SERVICE_SENDER_EN_RE = re.compile(
    r"\b(?:store|cloud|pay|app|bank|shop|mall|music|video|games|gaming|play|plus|"
    r"labs|studio|tech|inc|corp|llc|ltd|team|support|billing|service|services|"
    r"official|platform|network|express|airlines|hotel|ai|pro|tv|bot)\b",
    re.IGNORECASE,
)
_GENERIC_EN_ROLE_WORDS = frozenset({
    "support", "team", "billing", "service", "services", "official", "customer",
    "help", "info", "admin", "sales", "hr", "security", "account", "accounts",
    "mail", "email", "alert", "alerts", "notification", "notifications",
    "notify", "noreply", "no-reply", "system", "auto", "bot", "app", "pay",
    "store", "cloud", "shop", "mall", "bank", "platform", "network", "company",
    "corp", "inc", "llc", "ltd", "plus", "pro", "ai", "tv", "labs", "studio",
    "tech", "express", "airlines", "hotel", "music", "video", "games", "gaming",
    "play",
})
_SERVICE_SENDER_ZH_SUFFIX_RE = re.compile(
    r"^(?P<prefix>.+?)(?:商店|商城|应用|平台|服务|云服务|云计算|云盘|网盘|支付|钱包|"
    r"银行|信用卡|客服|官方|团队|通知|系统|中心|快递|物流|航空|酒店|出行|外卖|"
    r"视频|音乐|游戏|科技|公司|集团|网站|订阅|官网|客户端|公众号|小程序)$"
)
_GENERIC_ZH_PREFIX_RE = re.compile(r"^(?:官方|客户|系统|自动|默认|消息|邮件|服务|通知|中心|团队)+$")


def _normalize_brand_key(value: str) -> tuple[str, str]:
    spaced = " ".join(value.strip().lower().split())
    collapsed = re.sub(r"[\s\-_]+", "", spaced)
    return spaced, collapsed


def expand_sender_terms(sender: str) -> tuple[str, ...]:
    """Return canonical From-header substring terms for a sender filter.

    Explicit email addresses (`@`), domains (`.`), and plain person names
    never expand beyond their literal lowercased substring.
    """
    norm = sender.strip().lower() if isinstance(sender, str) else ""
    if not norm:
        return ()
    if "@" in norm or "." in norm:
        return (norm,)
    spaced, collapsed = _normalize_brand_key(norm)
    aliases = _BRAND_SENDER_ALIASES.get(spaced) or _BRAND_SENDER_ALIASES.get(collapsed)
    if not aliases:
        return (norm,)
    ordered: list[str] = [norm]
    for term in aliases:
        if term not in ordered:
            ordered.append(term)
    return tuple(ordered)


def is_brand_or_service_sender(sender: str) -> bool:
    """Return True only for brand/product/service/org sender tokens.

    Explicit email addresses, domains, ordinary person names, and generic
    single-word role tokens (e.g. ``support``, ``team``, ``billing``,
    ``noreply``, ``客服``, ``团队``, ``官方``, ``通知``) return False so
    strict fail-closed sender isolation is never weakened.
    """
    if not isinstance(sender, str):
        return False
    norm = sender.strip().lower()
    if not norm or "@" in norm or "." in norm:
        return False
    spaced, collapsed = _normalize_brand_key(norm)
    if spaced in _BRAND_SENDER_ALIASES or collapsed in _BRAND_SENDER_ALIASES:
        return True
    words = spaced.split()
    if (
        len(words) >= 2
        and _SERVICE_SENDER_EN_RE.search(spaced)
        and any(word not in _GENERIC_EN_ROLE_WORDS for word in words)
    ):
        return True
    m_zh = _SERVICE_SENDER_ZH_SUFFIX_RE.match(spaced)
    if m_zh:
        prefix = m_zh.group("prefix").strip()
        if prefix and not _GENERIC_ZH_PREFIX_RE.match(prefix):
            return True
    return False


def brand_evidence_terms(sender: str) -> tuple[str, ...]:
    """Literal terms required to admit a zero-hit brand/service fallback match."""
    terms = list(expand_sender_terms(sender))
    if not terms:
        return ()
    spaced, collapsed = _normalize_brand_key(sender)
    if spaced and spaced not in terms:
        terms.append(spaced)
    if collapsed and len(collapsed) >= 4 and collapsed not in terms:
        terms.append(collapsed)
    return tuple(terms)


def _brand_pattern(key: str) -> re.Pattern[str]:
    escaped = re.escape(key)
    if key.isascii():
        return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", re.IGNORECASE)
    return re.compile(escaped, re.IGNORECASE)


_BRAND_QUERY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (key, _brand_pattern(key)) for key in _BRAND_QUERY_KEYS
)


def detect_query_brand(query: str, search_query: str | None = None) -> str | None:
    """Detect an unambiguous known brand/service keyword in a query."""
    candidates = [text for text in (query, search_query) if isinstance(text, str) and text.strip()]
    for text in candidates:
        lowered = text.lower()
        for key, pattern in _BRAND_QUERY_PATTERNS:
            if pattern.search(lowered):
                return key
    return None


def query_brand_enrichment_terms(brand_key: str, search_query: str) -> tuple[str, ...]:
    """Return canonical parent-brand terms missing from ``search_query``."""
    lowered = search_query.lower() if isinstance(search_query, str) else ""
    extra = _BRAND_QUERY_ENRICHMENT.get(brand_key, ())
    return tuple(term for term in extra if term not in lowered)


def is_brand_mail_inquiry(query: str, brand_key: str) -> bool:
    """Return True when the query asks about emails received from ``brand_key``."""
    if not isinstance(query, str) or not brand_key:
        return False
    lowered = query.lower()
    escaped = re.escape(brand_key)
    if re.search(
        rf"(?:收到|收过|来信|发来|发过|来自)[^，。？！,?!]{{0,12}}{escaped}"
        rf"|{escaped}[^，。？！,?!]{{0,12}}(?:电子邮件|邮件|信件|来信|信|通知|收据|账单)"
        rf"|(?:from|by)\s+{escaped}(?![a-z0-9])"
        rf"|(?<![a-z0-9]){escaped}\s+(?:(?:latest|most\s+recent|recent|newest|last)\s+)?(?:e-?mails?|mails?|messages?|receipts?|notifications?)\b",
        lowered,
        re.IGNORECASE,
    ):
        return True
    return False


# ── Pure chronological / recency request detection ──────────────────────────

@dataclass(frozen=True)
class RecencyRequest:
    """Detected pure latest-N / chronological email request."""

    count: int | None = None
    explicit_count: bool = False
    is_superlative: bool = False


_CN_NUMERALS: dict[str, int] = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}
_EN_NUMERALS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_RECENCY_PLURAL_ZH_RE = re.compile(r"几|数|若干|些|哪些|有哪些|都有|所有|全部")

_RECENCY_ZH_COUNT_RE = re.compile(
    r"(?:最近|最新|最后|(?:刚|刚刚|新)(?:收到|发来|来))(?:收到|发来|来)?(?:的)?(?:这|那)?"
    r"(\d+|[一二两三四五六七八九十]+|几|数|若干)\s*(?:封|条|篇)(?:的)?(?:电子邮件|邮件|信件|来信|信)?"
)
_RECENCY_ZH_MAIL_RE = re.compile(
    r"(?:(?:最近|最新|最后)(?:收到|发来|来)?(?:的)?(?:这|那)?(?:封|条|篇)?|"
    r"(?:刚|刚刚|新)(?:收到|发来|来)(?:的)?(?:这|那)?(?:封|条|篇)?)"
    r"(?:电子邮件|邮件|信件|来信|信)"
)
_RECENCY_ZH_INVERTED_RE = re.compile(
    r"(?:邮箱|收件箱|电子邮件|邮件|信件)(?:里|里面|中)?(?:的)?"
    r"(?:最近|最新|最后|刚收到|刚刚收到)(?:的)?(?:这|那)?"
    r"(\d+|[一二两三四五六七八九十]+|几)\s*(?:封|条|篇)"
)
_RECENCY_EN_RE = re.compile(
    r"\b(?:(?:the\s+)?(?:top\s+)?(?P<pre>\d+|one|two|three|four|five|six|seven|eight|nine|ten|few|several)\s+)?"
    r"(?P<qual>latest|most\s+recent|newest|last|just\s+received|newly\s+received|recently\s+received|recent)\s+"
    r"(?:(?P<post>\d+|one|two|three|four|five|six|seven|eight|nine|ten|few|several)\s+)?"
    r"(?:received\s+|incoming\s+)?(?P<noun>e-?mails?|mails?|messages?)\b",
    re.IGNORECASE,
)

_RECENCY_ZH_BOILERPLATE_RE = re.compile(
    "|".join(
        sorted(
            (
                "是什么时候收到的", "是什么时候发的", "是什么时候来的", "是什么时候",
                "是什么时间收到的", "是什么时间发的", "是什么时间", "是什么日期",
                "是啥时候收到的", "是啥时候发的", "是啥时候", "是啥时间",
                "是哪天收到的", "是哪天发的", "是哪一天", "是哪天",
                "是几点收到的", "是几点发的", "是几点钟", "是几点", "是几月几号", "是几号",
                "是什么内容", "是什么主题", "是什么标题",
                "什么时候收到的", "什么时候收到", "什么时候发的", "什么时候发", "什么时候来的", "什么时候",
                "什么时间收到的", "什么时间收到", "什么时间发的", "什么时间发", "什么时间",
                "啥时候收到的", "啥时候发的", "啥时候发", "啥时候", "啥时间",
                "哪天收到的", "哪天发的", "哪天发", "哪一天", "哪天",
                "几点收到的", "几点发的", "几点发", "几点钟", "几月几号", "几号",
                "说的是什么", "说的是啥", "说了些什么", "说了什么", "说的啥", "说了啥", "说啥",
                "讲的是什么", "讲了些什么", "讲了什么", "讲的啥", "讲了啥", "讲啥",
                "写的是什么", "写了些什么", "写了什么", "写的啥", "写了啥", "写啥",
                "发了些什么", "发了什么", "发的什么", "发了啥", "发的啥",
                "内容是什么", "内容是啥", "什么内容", "啥内容",
                "主要内容", "具体内容", "有什么内容", "有什么事",
                "发件人是谁", "是谁发给我的", "是谁发来的", "是谁发的", "是谁寄来的", "是谁寄的", "是谁写的",
                "谁发给我的", "谁发来的", "谁发的", "谁寄来的", "谁寄的", "谁写的",
                "哪个邮箱发的", "哪个邮箱", "什么邮箱",
                "发送时间", "发件时间", "收件时间", "收到时间", "来信时间", "时间是什么",
                "发送日期", "发件日期", "收件日期", "收到日期", "日期是什么",
                "标题是什么", "主题是什么", "什么标题", "什么主题", "啥标题", "啥主题",
                "何时发的", "何时收到",
                "总结一下", "概括一下", "梳理一下", "查一下", "看一下", "列一下",
                "列出一下", "找一下", "读一下", "告诉我", "帮我看看", "帮我查",
                "帮我找", "帮我读", "帮我回复", "帮我总结", "电子邮件", "收件箱",
                "发过来的", "发来的", "收到的", "给我的", "刚刚收到", "刚收到",
                "新收到", "刚刚来", "刚来", "新来", "有没有", "有哪些", "有什么",
                "是什么", "是啥", "是不是", "是谁", "请问", "帮我", "帮忙", "麻烦",
                "给我", "能不能", "可以", "能否", "我想", "我要", "看看", "看下",
                "查找", "查看", "找出", "列出", "展示", "显示", "说说", "总结",
                "概括", "摘要", "梳理", "读取", "打开", "获取", "回复", "内容",
                "正文", "信息", "主题", "标题", "详情", "情况", "发件人", "寄件人",
                "发信人", "时间", "日期", "时候", "里面", "邮箱", "我的",
                "这个", "那个", "这些", "那些", "哪些", "一下", "何时", "几点",
                "最近", "最新", "最后", "刚刚", "收到", "发来", "来的", "发的",
                "邮件", "信件", "来信", "若干", "请", "的", "了", "着", "过",
                "都", "下", "里", "中", "内", "我", "这", "那", "哪", "吗",
                "呢", "啊", "呀", "吧",
            ),
            key=len,
            reverse=True,
        )
    )
)
_RECENCY_EN_BOILERPLATE_RE = re.compile(
    r"\b(?:"
    r"please|can|could|would|you|show|tell|give|list|find|get|read|open|check|"
    r"summarize|summary|describe|explain|reply|to|me|my|i|the|a|an|of|in|on|"
    r"for|about|what's|whats|what|who's|who|when|is|are|was|were|did|does|do|"
    r"say|says|said|sent|from|sender|time|timestamp|date|arrive|arrived|body|"
    r"title|content|contents|subject|details|inbox|mailbox|latest|most|recent|"
    r"recently|newest|last|just|newly|received|incoming|e-?mails?|mails?|"
    r"messages?|top|few|several"
    r")\b",
    re.IGNORECASE,
)
_RECENCY_PUNCT_RE = re.compile(
    r"[，。？！、；：\"\"''（）()【】\[\]{}<>《》,.?!;:'\"~·\-—…/\\|\s]+"
)
_RELATIVE_DATE_PHRASES: tuple[str, ...] = (
    "今天", "今日", "当天", "today",
    "昨天", "昨日", "yesterday",
    "本周", "这周", "这一周", "this week",
    "上周", "上一周", "last week",
    "本月", "这个月", "this month",
    "上月", "上个月", "last month",
    "今年", "本年", "this year",
)


def _parse_recency_count(raw: str | None) -> int | None:
    if not raw:
        return None
    token = raw.strip().lower()
    if token.isdigit():
        value = int(token)
        return value if 1 <= value <= 50 else None
    if token in _EN_NUMERALS:
        return _EN_NUMERALS[token]
    if token in _CN_NUMERALS:
        return _CN_NUMERALS[token]
    if "十" in token:
        parts = token.split("十", 1)
        tens = 1 if not parts[0] else _CN_NUMERALS.get(parts[0])
        ones = 0 if not parts[1] else _CN_NUMERALS.get(parts[1])
        if tens is not None and ones is not None:
            value = tens * 10 + ones
            return value if 1 <= value <= 50 else None
    return None


def _strip_active_filter_terms(text: str, filters: Mapping[str, Any] | None) -> str:
    if not filters:
        return text
    cleaned = text
    sender = filters.get("sender")
    if isinstance(sender, str) and sender.strip():
        for term in sorted(expand_sender_terms(sender), key=len, reverse=True):
            cleaned = cleaned.replace(term, " ")
        cleaned = re.sub(
            r"发件人为|发件人是|发件人|来自|发来的|发过来的|发的|给我的|\b(?:from|sent\s+by|by)\b",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
    labels = filters.get("labels")
    if isinstance(labels, list) and labels:
        for lbl in sorted((item.strip().lower() for item in labels if isinstance(item, str) and item.strip()), key=len, reverse=True):
            cleaned = cleaned.replace(lbl, " ")
        cleaned = re.sub(
            r"标签为|标签是|标签|标记为|分类为|\b(?:labelled|labeled|tagged|with\s+label|label|tag)\b",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
    date_hint = filters.get("date_hint")
    if isinstance(date_hint, str) and date_hint.strip():
        hint = date_hint.strip().lower()
        cleaned = cleaned.replace(hint, " ")
        date_phrase_map = {
            "今天": ("今天", "今日", "当天", "today"),
            "today": ("今天", "今日", "当天", "today"),
            "昨天": ("昨天", "昨日", "yesterday"),
            "yesterday": ("昨天", "昨日", "yesterday"),
            "本周": ("本周", "这周", "这一周", "this week"),
            "这周": ("本周", "这周", "这一周", "this week"),
            "this week": ("本周", "这周", "这一周", "this week"),
            "上周": ("上周", "上一周", "last week"),
            "last week": ("上周", "上一周", "last week"),
            "本月": ("本月", "这个月", "this month"),
            "这个月": ("本月", "这个月", "this month"),
            "this month": ("本月", "这个月", "this month"),
            "上月": ("上月", "上个月", "last month"),
            "上个月": ("上月", "上个月", "last month"),
            "last month": ("上月", "上个月", "last month"),
            "今年": ("今年", "本年", "this year"),
            "this year": ("今年", "本年", "this year"),
        }
        for phrase in date_phrase_map.get(hint, ()):
            cleaned = re.sub(
                rf"\b{re.escape(phrase)}\b" if phrase.isascii() else re.escape(phrase),
                " ",
                cleaned,
                flags=re.IGNORECASE,
            )
        is_iso_hint = False
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", hint):
            is_iso_hint = True
            y, m, d = (int(part) for part in hint.split("-"))
            cleaned = re.sub(rf"{y}\s*年\s*0?{m}\s*月\s*0?{d}\s*[日号]?", " ", cleaned)
        elif re.fullmatch(r"\d{4}-\d{2}", hint):
            is_iso_hint = True
            y, m = (int(part) for part in hint.split("-"))
            cleaned = re.sub(rf"{y}\s*年\s*0?{m}\s*月", " ", cleaned)
        elif _ISO_DATE_RANGE_RE.fullmatch(hint):
            is_iso_hint = True
        if is_iso_hint:
            for phrase in _RELATIVE_DATE_PHRASES:
                cleaned = re.sub(
                    rf"\b{re.escape(phrase)}\b" if phrase.isascii() else re.escape(phrase),
                    " ",
                    cleaned,
                    flags=re.IGNORECASE,
                )
    return cleaned


def _extract_recency_cue_with_span(text: str) -> tuple[RecencyRequest, tuple[int, int]] | None:
    lowered = text.strip().lower()
    if not lowered:
        return None
    m_zh_count = _RECENCY_ZH_COUNT_RE.search(lowered) or _RECENCY_ZH_INVERTED_RE.search(lowered)
    if m_zh_count:
        raw_num = m_zh_count.group(1)
        if raw_num in {"几", "数", "若干"}:
            return (
                RecencyRequest(count=None, explicit_count=False, is_superlative=True),
                m_zh_count.span(),
            )
        count = _parse_recency_count(raw_num)
        if count is None:
            return None
        return (
            RecencyRequest(count=count, explicit_count=True, is_superlative=True),
            m_zh_count.span(),
        )
    m_zh_mail = _RECENCY_ZH_MAIL_RE.search(lowered)
    if m_zh_mail:
        matched = m_zh_mail.group(0)
        is_superlative = any(
            marker in matched
            for marker in ("最新", "最后", "刚收到", "刚刚收到", "新收到", "刚来", "刚刚来", "新来", "这封", "那封")
        )
        if _RECENCY_PLURAL_ZH_RE.search(lowered):
            return (
                RecencyRequest(count=None, explicit_count=False, is_superlative=is_superlative),
                m_zh_mail.span(),
            )
        if any(marker in matched for marker in ("刚收到", "刚刚收到", "新收到", "刚来", "刚刚来", "新来", "这封", "那封")):
            return (
                RecencyRequest(count=1, explicit_count=False, is_superlative=True),
                m_zh_mail.span(),
            )
        return (
            RecencyRequest(count=None, explicit_count=False, is_superlative=is_superlative),
            m_zh_mail.span(),
        )
    m_en = _RECENCY_EN_RE.search(lowered)
    if m_en:
        raw_num = m_en.group("pre") or m_en.group("post")
        qual = " ".join((m_en.group("qual") or "").lower().split())
        noun = (m_en.group("noun") or "").lower()
        if raw_num:
            if raw_num.lower() in {"few", "several"}:
                return (
                    RecencyRequest(count=None, explicit_count=False, is_superlative=True),
                    m_en.span(),
                )
            count = _parse_recency_count(raw_num)
            if count is None:
                return None
            return (
                RecencyRequest(count=count, explicit_count=True, is_superlative=True),
                m_en.span(),
            )
        is_superlative = qual not in {"recent", "recently received"}
        if not noun.endswith("s"):
            return (
                RecencyRequest(count=1, explicit_count=True, is_superlative=is_superlative),
                m_en.span(),
            )
        return (
            RecencyRequest(count=None, explicit_count=False, is_superlative=is_superlative),
            m_en.span(),
        )
    return None


def _recency_residual(
    text: str,
    filters: Mapping[str, Any] | None,
    *,
    cue_span: tuple[int, int] | None = None,
) -> str:
    lowered = text.strip().lower()
    if cue_span is not None:
        start, end = cue_span
        lowered = lowered[:start] + " " + lowered[end:]
    else:
        sub = _extract_recency_cue_with_span(lowered)
        if sub is not None:
            start, end = sub[1]
            lowered = lowered[:start] + " " + lowered[end:]
    cleaned = _strip_active_filter_terms(lowered, filters)
    cleaned = _RECENCY_EN_BOILERPLATE_RE.sub(" ", cleaned)
    cleaned = _RECENCY_ZH_BOILERPLATE_RE.sub(" ", cleaned)
    cleaned = _RECENCY_PUNCT_RE.sub("", cleaned)
    return cleaned.strip()


def detect_recency_request(
    query: str,
    *,
    search_query: str | None = None,
    filters: Mapping[str, Any] | None = None,
) -> RecencyRequest | None:
    """Detect a pure chronological latest-N email request without topical terms.

    Returns ``None`` whenever any topical/content/entity residual (including
    numbers such as form/year identifiers like ``1099`` or ``2025``) remains in
    either ``query`` or ``search_query``.
    """
    if not isinstance(query, str) or not query.strip():
        return None
    extracted = _extract_recency_cue_with_span(query)
    if extracted is None:
        return None
    cue, span = extracted
    if _recency_residual(query, filters, cue_span=span):
        return None
    if isinstance(search_query, str) and search_query.strip():
        if _recency_residual(search_query, filters):
            return None
    return cue


def _has_user_label_request(query: str, history: Any = None) -> bool:
    if isinstance(query, str) and LABEL_REQUEST_RE.search(query):
        return True
    if not history:
        return False
    for msg in history:
        if isinstance(msg, Mapping) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str) and LABEL_REQUEST_RE.search(content):
                return True
    return False


def sanitize_extracted_filters(
    parsed: Any,
    query: str,
    *,
    now: datetime | None = None,
    history: Any = None,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and sanitize LLM-extracted retrieval filters with fail-closed semantics."""
    # Python's JSON decoder accepts NaN/Infinity (including exponent overflow).
    # Reject non-finite or non-JSON values before preserving model output in diagnostics.
    try:
        json.dumps(parsed, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("filters 包含非有限或无效 JSON 值") from exc
    if diagnostics is not None:
        diagnostics["parsed_filters"] = deepcopy(parsed)
    clock = datetime.now(timezone.utc) if now is None else now
    FilterSpec.from_mapping(parsed, now=clock)
    filters: dict[str, Any] = deepcopy(parsed)
    # Model-inferred topics/source descriptions must not narrow the corpus
    # to nonexistent labels. Keep original wording on single-turn queries, while
    # preserving resolved multi-turn search queries when history is present.
    if filters.get("labels") and not _has_user_label_request(query, history):
        filters["labels"] = []
        if not history:
            filters["query"] = query
    # Pure superlative / counted latest-N recency queries ("最近一封邮件说的是什么？",
    # "最新3封邮件", "刚收到的邮件", "latest email", "most recent 3 emails") ask for
    # chronological order rather than a 14-day cutoff. Clear an LLM-inferred generic
    # "最近"/"recent" hint ONLY on superlative/counted cues while strictly keeping
    # explicit calendar windows ("今天", "本周", "2026-12-04") AND windowed generic
    # requests ("总结最近的邮件", "最近收到的邮件有哪些", "Summarize my recent emails").
    raw_hint = filters.get("date_hint", "")
    if isinstance(raw_hint, str) and raw_hint.strip().lower() in {"最近", "recent", "recently"}:
        recency = detect_recency_request(query, search_query=filters.get("query"), filters=filters)
        if recency is not None and recency.is_superlative:
            filters["date_hint"] = ""
    return filters


class FilterCoverageError(ValueError):
    """The bounded scope scan cannot establish complete filter coverage."""


class InvalidDateHintError(ValueError):
    """The supplied date_hint is unsupported, invalid, or ambiguous."""


_ISO_DATE_RANGE_RE = re.compile(
    r"([0-9]{4}-[0-9]{2}-[0-9]{2})(?:\s*(?:至|到|to|~|—|\.\.)\s*|\s+-\s+)([0-9]{4}-[0-9]{2}-[0-9]{2})"
)
_RELATIVE_DAYS_RE = re.compile(
    r"(?:(?:最近|近|过去)\s*([0-9]+)\s*天|(?:last|past)\s+([0-9]+)\s+days?|(?:last|past)_([0-9]+)_days?|([0-9]+)d)"
)
_RELATIVE_WEEKS_RE = re.compile(
    r"(?:(?:最近|近|过去)\s*([0-9]+)\s*周|(?:last|past)\s+([0-9]+)\s+weeks?|(?:last|past)_([0-9]+)_weeks?)"
)


def _next_month(value):
    return value.replace(year=value.year + 1, month=1) if value.month == 12 else value.replace(month=value.month + 1)


def date_window(date_hint: str, now: datetime):
    """Return a timezone-aware [start, end) interval; reject unknown date hints."""
    if not isinstance(date_hint, str):
        raise InvalidDateHintError("不支持的 date_hint，请使用日历关键词、相对天数/周数或 ISO 日期/日期区间")
    hint = " ".join(date_hint.strip().lower().split())
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    week = today - timedelta(days=today.weekday())
    month = today.replace(day=1)
    previous_month = (month - timedelta(days=1)).replace(day=1)
    quarter_month = ((today.month - 1) // 3) * 3 + 1
    this_quarter = month.replace(month=quarter_month)
    next_quarter = (
        month.replace(year=today.year + 1, month=1)
        if quarter_month == 10
        else month.replace(month=quarter_month + 3)
    )
    previous_quarter = (
        month.replace(year=today.year - 1, month=10)
        if quarter_month == 1
        else month.replace(month=quarter_month - 3)
    )
    this_year = month.replace(month=1)
    previous_year = month.replace(year=today.year - 1, month=1)
    next_year = month.replace(year=today.year + 1, month=1)
    aliases = {
        "今天": (today, today + timedelta(days=1)), "today": (today, today + timedelta(days=1)),
        "昨天": (today - timedelta(days=1), today), "yesterday": (today - timedelta(days=1), today),
        "前天": (today - timedelta(days=2), today - timedelta(days=1)),
        "day before yesterday": (today - timedelta(days=2), today - timedelta(days=1)),
        "本周": (week, week + timedelta(days=7)), "这周": (week, week + timedelta(days=7)),
        "this week": (week, week + timedelta(days=7)),
        "上周": (week - timedelta(days=7), week), "last week": (week - timedelta(days=7), week),
        "本月": (month, _next_month(month)), "这个月": (month, _next_month(month)),
        "this month": (month, _next_month(month)),
        "上月": (previous_month, month), "上个月": (previous_month, month), "last month": (previous_month, month),
        "本季度": (this_quarter, next_quarter), "这个季度": (this_quarter, next_quarter),
        "this quarter": (this_quarter, next_quarter),
        "上季度": (previous_quarter, this_quarter), "上个季度": (previous_quarter, this_quarter),
        "last quarter": (previous_quarter, this_quarter),
        "今年": (this_year, next_year), "本年": (this_year, next_year), "this year": (this_year, next_year),
        "去年": (previous_year, this_year), "last year": (previous_year, this_year),
        "最近": (now - timedelta(days=14), now), "recent": (now - timedelta(days=14), now),
        "recently": (now - timedelta(days=14), now),
        "最近一周": (now - timedelta(days=7), now), "近一周": (now - timedelta(days=7), now),
        "过去一周": (now - timedelta(days=7), now), "past week": (now - timedelta(days=7), now),
        "past_week": (now - timedelta(days=7), now),
        "最近一个月": (now - timedelta(days=30), now), "近一个月": (now - timedelta(days=30), now),
        "过去一个月": (now - timedelta(days=30), now), "最近1个月": (now - timedelta(days=30), now),
        "近1个月": (now - timedelta(days=30), now), "过去1个月": (now - timedelta(days=30), now),
        "past month": (now - timedelta(days=30), now), "past_month": (now - timedelta(days=30), now),
    }
    if hint in aliases:
        return aliases[hint]
    rel_days = _RELATIVE_DAYS_RE.fullmatch(hint)
    if rel_days:
        days = int(next(group for group in rel_days.groups() if group is not None))
        if not 1 <= days <= 365:
            raise InvalidDateHintError("date_hint 相对天数必须在 1 到 365 之间")
        return now - timedelta(days=days), now
    rel_weeks = _RELATIVE_WEEKS_RE.fullmatch(hint)
    if rel_weeks:
        weeks = int(next(group for group in rel_weeks.groups() if group is not None))
        if not 1 <= weeks <= 52:
            raise InvalidDateHintError("date_hint 相对周数必须在 1 到 52 之间")
        return now - timedelta(days=7 * weeks), now
    if re.fullmatch(r"[0-9]{4}", hint):
        year = int(hint)
        if not 1970 <= year <= 2100:
            raise InvalidDateHintError("date_hint 年份必须在 1970 到 2100 之间")
        return (
            datetime(year, 1, 1, tzinfo=now.tzinfo),
            datetime(year + 1, 1, 1, tzinfo=now.tzinfo),
        )
    dates = _ISO_DATE_RANGE_RE.fullmatch(hint)
    if dates:
        try:
            start = datetime.fromisoformat(dates[1]).replace(tzinfo=now.tzinfo)
            end = datetime.fromisoformat(dates[2]).replace(tzinfo=now.tzinfo) + timedelta(days=1)
        except (ValueError, OverflowError) as exc:
            raise InvalidDateHintError("date_hint 包含无效的 ISO 日期区间") from exc
        if start >= end:
            raise InvalidDateHintError("date_hint 起始日期不能晚于结束日期")
        return start, end
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", hint):
        try:
            start = datetime.fromisoformat(hint).replace(tzinfo=now.tzinfo)
            end = start + timedelta(days=1)
        except (ValueError, OverflowError) as exc:
            raise InvalidDateHintError("date_hint 包含无效的 ISO 日期") from exc
        return start, end
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}", hint):
        try:
            start = datetime.fromisoformat(hint + "-01").replace(tzinfo=now.tzinfo)
            end = _next_month(start)
        except (ValueError, OverflowError) as exc:
            raise InvalidDateHintError("date_hint 包含无效的 ISO 年月") from exc
        return start, end
    raise InvalidDateHintError("不支持的 date_hint，请使用日历关键词、相对天数/周数或 ISO 日期/日期区间")


@dataclass(frozen=True)
class FilterSpec:
    sender: str = ""
    labels: frozenset[str] = frozenset()
    start: datetime | None = None
    end: datetime | None = None

    @classmethod
    def from_mapping(cls, filters: dict, *, now: datetime):
        if not isinstance(filters, dict):
            raise ValueError("filters 必须是对象")
        if set(filters) - {"query", "sender", "date_hint", "labels"}:
            raise ValueError("filters 包含不支持的条件")
        for key in ("query", "sender", "date_hint"):
            if key in filters and not isinstance(filters[key], str):
                raise ValueError(f"filters.{key} 必须是字符串")
        labels = filters.get("labels", [])
        if not isinstance(labels, list) or any(not isinstance(item, str) or not item.strip() for item in labels):
            raise ValueError("filters.labels 必须是非空字符串列表")
        hint = filters.get("date_hint", "").strip()
        start, end = date_window(hint, now) if hint else (None, None)
        return cls(filters.get("sender", "").strip().lower(),
                   frozenset(label.strip().lower() for label in labels), start, end)

    @property
    def active(self):
        return bool(self.sender or self.labels or self.start is not None)

    @property
    def sender_terms(self) -> tuple[str, ...]:
        return expand_sender_terms(self.sender)

    def matches(self, metadata: dict) -> bool:
        if not isinstance(metadata, dict):
            return False
        if self.sender:
            sender = " ".join(
                value for value in (metadata.get("sender", ""), metadata.get("sender_name", ""))
                if isinstance(value, str)
            ).lower()
            if not any(term in sender for term in self.sender_terms):
                return False
        if self.labels:
            actual = metadata.get("labels", [])
            try:
                actual = json.loads(actual) if isinstance(actual, str) else actual
                names = metadata.get("label_names", [])
                names = json.loads(names) if isinstance(names, str) else names
                if isinstance(actual, list) and isinstance(names, list):
                    actual = actual + names
            except (ValueError, TypeError):
                return False
            if not isinstance(actual, list) or not self.labels.issubset({item.strip().lower() for item in actual if isinstance(item, str)}):
                return False
        if self.start is not None:
            value = metadata.get("date", "")
            try:
                dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    first = dt.replace(tzinfo=self.start.tzinfo, fold=0)
                    second = dt.replace(tzinfo=self.start.tzinfo, fold=1)
                    if (first.utcoffset() != second.utcoffset() or
                            first.astimezone(timezone.utc).astimezone(self.start.tzinfo).replace(tzinfo=None) != dt):
                        raise FilterCoverageError("Index contains an ambiguous or nonexistent local date; normalize its timezone before filtering")
                    dt = dt.replace(tzinfo=self.start.tzinfo)
                if not self.start <= dt < self.end:
                    return False
            except FilterCoverageError:
                raise
            except (ValueError, TypeError, AttributeError):
                return False
        return True
