"""OpenAI 兼容的记忆代理（N12，D-062）：任何用 OpenAI SDK 的应用，把 base_url 指过来就有了长期记忆。

    client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="<CUEMEM_API_TOKEN 或任意值>")
    client.chat.completions.create(model="gpt-5.4-mini", messages=[...], user="alice")

对标 Mem0 的 proxy（OpenAI 兼容的包装）与 Supermemory 的 Memory Router（改 base URL 的透明代理）。
它们每一轮都检索；这里每一轮先过检索控制器（N7）：

1. **想起**：对最后一句用户消息跑控制器，选 L0（不检索，只给画像）/ L1 / L2；当前会话里
   已经写进记忆、并且原样还在请求里的轮，检索时排除。最后一句用户消息之后还有助手或工具的
   消息时（工具调用的后续请求，见 _last_user）不再检索一次：这个会话上一次为同一句用户消息
   想起的证据块原样再用（见 Kept），响应头照它写；没有留着的（重启、停放过的会话、用户消息
   改过）或者之后这个空间遗忘过时，对那句用户消息重新想起。用户消息之后只有系统（system、
   developer）消息的请求（有的框架每轮在末尾加提醒）是新的一轮，与以用户消息结尾的相同
   （第十轮体检 Q4）；
2. **注入**：取到的画像、带有效期的事实与对话片段排成和 reader 相同的证据块，放在最后一句
   用户消息的前面（与 Mem0 的 proxy 相同的位置）；系统提示与之前的消息不动，
   供应商的前缀缓存照常命中。Chat Completions 没有状态，工具调用的后续请求里调用方重发的
   用户消息不带证据块：照上一步再放进同一句用户消息，转发的请求到这句为止与第一次逐字节
   相同，一轮之内的工具循环前缀缓存接着命中（下一句用户消息的请求里，之前的用户消息照旧
   不带证据块）；
3. **转发**：按配置里的模型目录转发给上游（model 是配置里的别名或模型 ID；不认识的模型默认
   改用 agent 角色的模型并记一条警告，proxy.unknown_model: reject 时返回 400；目录里供应商的
   Key 没设置的模型返回 503 model_not_available，GET /v1/models 也不列它们），流式与非流式
   都支持，响应原样返回；控制器的决定与实际用的模型（X-CueMem-Model）放在响应头里；
4. **写回**：用户的话（含图片）与回答在线写入原始日志（不调用 LLM）；上游出错时不写，流式
   回答中途断开（客户端停下）只写用户的话。写不进去（向量接口暂时不可用等）时留着，这个会话
   下一次写回或结束之前再写（见 Run；一个会话最多留 MAX_UNSAVED 次、MAX_UNSAVED_BYTES，超出的
   丢掉最早的、记警告）。n > 1 时几个回答都原样返回，写进记忆的只有第一个（流式与非流式相同）；
   回答的 content 是内容块的列表时只写其中的文字（见 _answer_text）。会话进行中不抽取事实，
   空闲超过 idle_minutes 后整个会话交给后台抽取（与 Agent 的做法相同，D-045）。

身份：请求体里的 user 字段，或请求头 X-CueMem-User（可加 X-CueMem-Agent；不是 ASCII 的 ID 写成
utf-8''%E5%BC%A0%E4%B8%89 这样的 UTF-8 百分号编码，见 auth.header_id，或者放进 user 字段）；
会话：请求头 X-CueMem-Session（不是 ASCII 的或超过 80 个字符的名字换成带哈希后缀的 ID，见
_session_name；实际用的 ID 在响应头里），不给时自动切分：请求里没有之前的消息（调用方开始了
新的一段对话）或者空闲超过 idle_minutes 时开新的会话。并行的多段对话要各带自己的会话头，
否则会混进同一个会话。
一个用户（记忆空间）内存里同时进行中的会话最多 CUEMEM_MAX_OPEN_SESSIONS 个（默认 64）：再开新的时
先停放最久没有请求的那个（会话照旧进行中、不抽取，调用方回来时接着写，闲置太久时照常交给抽取；
整个进程最多停放 PARKED_KEPT 个，再多时停放得最多的那个令牌——管理令牌、不鉴权时是那个用户——
最早停放的交给抽取）；有请求还没
答完（在等上游、流还没读完）或者留着没写进去的写回的会话不停放，都是这样时 429（见
_make_room）。
都没有用户、又没配默认用户时，请求原样转发、不碰记忆。限定作用域的令牌（api/auth.py）只能用
作用域里的用户与 Agent（包括配置的默认用户）：之外的 403（OpenAI 格式），在检索、开会话与转发
之前。

作用域不是花费的上限：请求里的 model、n、max_tokens 与供应商的开关（enable_thinking 等）原样
转发。转发出去的每一次补全在用量账本里记一行（第九轮体检 P10；cuemem usage 的 proxy 角色）：
供应商、模型别名、上游报的 token 数与照目录标价算的成本，没有用户、令牌与文字；算法与内部
调用相同（LLMClient.account）。非流式照响应体里的 usage 记；流式只有上游发了带 usage 的块才
记得了（调用方写了 stream_options: {"include_usage": true}），代理不替调用方加这个参数（转发的
请求逐字节不变；只有 /v1/responses 的流式由代理加），没有 usage 的流记成 proxy-unmetered
角色的一行（token 数是 0，看得出有多少次没计量）。上游出错的请求不记；账本写不进去时只记
警告，回答照样返回。限定作用域的令牌可以另外写（第四轮体检，见 api/auth.py；不写时转发的请求
逐字节不变）：
models（只能用这些模型，之外 403；目录里的 extra_body 盖过调用方给的；列出的别名只放行它自己，
不放行同一个模型 ID 的别的别名，见 _upstream）与 max_output_tokens（max_tokens、
max_completion_tokens 不超过它，并且总按这个模型在目录里的写法 max_tokens_param 写上一份；n 只能
是 1，否则 400）。都在检索、开会话与转发之前查。max_output_tokens 管不住调用方的开关
（enable_thinking、thinking），只有 models 管得住。

按令牌的每日预算（第十轮体检 Q19）：令牌写了 max_daily_tokens 时，它经 /v1/chat/completions 与
/v1/responses 转发的补全，上游报的输入加输出的 token 数按（令牌的名字，服务器本地的日期）累计
（账本里的 key_usage 表，与 cuemem usage --today 同一个“今天”；不写这一项的令牌不记、账本里
没有这张表），到了预算之后的请求 429（rate_limit_error，code 是 budget_exceeded，Retry-After 是
到本地零点的秒数），在检索、开会话与转发之前。数的是 token 不是钱：目录里的标价币种不一、有
错峰系数。请求开始之前查，已经在路上的请求（最多 max_concurrent 个）还会用掉一些，可能超出。
每次查都读账本：重启之后还在，与写同一个账本文件的另一个进程合计（同一个数据目录上的 cuemem serve
与 cuemem proxy，要设了 CUEMEM_ALLOW_SHARED_DB=1 才开得起来）；
账本写不进去时只按这个进程自己记的数算。这种令牌的流式请求由代理加上 stream_options:
{"include_usage": true}（不然数不了），上游多发的那个只有用量的块不转给没要它的调用方；不认
stream_options 的上游会因此回 400。管不到的：/v1/embeddings、/api、/api/v1、/mcp，与这个令牌
写进去的内容之后抽取、向量化的花费；上游没报用量的 200 只数次数（unmetered）。调用方中途停下
的流除外（第十轮复审）：用量的块排在回答的最后一块之后，读到 finish_reason 就断开的调用方拿到了
整个回答、却一个 token 也不记，预算就拦不住它。这样的流按估计数记（_rough_tokens：转发的请求体
与已经收到的回答里的文字，汉字等一个字一个 token，别的三个字符一个，一张 data URL 的图片算
IMAGE_TOKENS 个），同样算一次 unmetered；偏高偏低都有，读完的流照旧按上游报的数。

另外两个 OpenAI 兼容的接口：
- /v1/responses：Responses API 的一个子集——输入是文字（字符串或 input_text 的消息）与用户
  消息里的图片（input_image 的 data URL 或网址，与 /v1/chat/completions 一样只存 data URL），
  instructions、max_output_tokens、temperature、top_p，以及 reasoning.effort、text.verbosity
  与 text.format 的 json_object / json_schema（结构化输出，换成 reasoning_effort、verbosity 与
  response_format 转发）。换成 Chat Completions 走上面同样的想起、注入、转发与写回，回答写成
  Responses 的格式；stream: true 时是 Responses 的事件流（只有文字，见 _ResponsesRelay；这条
  路替调用方向上游要 stream_options.include_usage）。工具、file_id 的图片、reasoning.summary、
  background 与 previous_response_id 等返回 501（OpenAI 格式的出错，带 x-should-retry:
  false），用 /v1/chat/completions；
- /v1/embeddings：交给配置里的向量模型（与记忆共用一个，不碰记忆、不进向量缓存），支持
  encoding_format 的 float 与 base64。

trace 与日志（第十轮体检 Q13；以前这里的事件都记在没有打开的 trace 上，哪里也没写）：
检索与写入照旧各写各的 retrieve、append。请求里有别的事——想起失败（proxy_recall_failed）、再用了
留着的证据块（proxy_recall 带 reused）、写回没写进去（proxy_write_failed，kept 说留没留着重试）、
写回丢掉了（proxy_write_dropped，reason 是 forgotten / backlog）、流没读完
（proxy_stream_incomplete）——时在请求答完时另写一行名字是 proxy 的 trace（_write_trace），
属性只有 space、session、stream、level、recalled 与 model，事件里只有计数、档位、出错的类型名
与状态码：没有提问、回答、记忆 ID 与出错的原文，所以按内容遗忘不用找它，删除空间按 space 删掉
它，过期按日期。照常想起、照常写回的请求不多写这一行。会话收尾（闲置、开了新的一段、退出）时
丢掉或写不进去的记在名字是 proxy_close 的一行里。空间在请求期间被删掉、之后还是空的时不写。
另外记日志（cuemem.api.proxy）：想起失败一条警告（同一个用户同一种出错只记一次，想起成功之后
再记）；写回留着重试时一条警告（一个会话留着的都写进去之前只记一次）；因为遗忘丢掉的写回记
INFO。

请求体必须是 Content-Type: application/json，别的网站发来的浏览器请求（Origin 与 Host 不同）一律
403（api.app.SameOriginOnly）：否则任何网页都能借访问者的浏览器往本机的代理写记忆、花上游的额度。
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import re
import threading
import time
import uuid
from collections import Counter, OrderedDict, deque
from collections.abc import AsyncIterator, Callable, Collection, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Annotated, Any

import anyio
import anyio.to_thread
import httpx2
import numpy as np
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from cuemem import __version__
from cuemem.api.auth import (
    AnyKeys,
    Keys,
    Principal,
    guard,
    header_id,
    identity_headers,
    principal_of,
    space_cap_message,
    spaces_over_cap,
)
from cuemem.api.docs import add_docs
from cuemem.api.failures import provider_failure
from cuemem.api.limits import MAX_BODY_BYTES, MAX_OPEN_SESSIONS_ENV, open_session_limit
from cuemem.config import ModelSpec, UnknownModel
from cuemem.core.ids import sortable_session_id
from cuemem.core.trace import Trace, error_fields
from cuemem.embed import CachedEmbedder, TextEmbedder
from cuemem.errors import EmbeddingAPIError, VectorStoreFullError
from cuemem.evidence import (
    in_context_rounds,
    inject_evidence,
    message_text,
    payload_size,
    recall_evidence,
    stored_text,
)
from cuemem.llm.types import Usage
from cuemem.memory import MemorySystem, RecallMode
from cuemem.sdk import Memory, space_for
from cuemem.write.online import worth_retrying

logger = logging.getLogger(__name__)

_SESSION_ID = re.compile(r"[^A-Za-z0-9_.:-]")


def _session_name(raw: str) -> str:
    """请求头 X-CueMem-Session → 会话 ID（A-Za-z0-9_.:- 之外的字符换成 _，最多 80 个字符）。

    不超过 80 个字符的 ASCII 名字与以前相同。不是 ASCII 的（原样的 UTF-8，或 utf-8''<百分号
    编码>，见 auth.header_id：同一个名字的两种写法得到同一个 ID）与更长的：前 64 个字符加上
    名字的 SHA-1 的前 8 位（第十轮体检 Q8，与集成里的做法相同）。以前不是 ASCII 的字符全成了
    _、80 个字符之后的直接截掉：'订单一' 与 '订单二' 都是 '___'，两段对话并成一个会话。只差在
    被换掉的 ASCII 标点上的名字（'a b' 与 'a_b'）照旧是同一个：已有的 ID 不变。"""
    try:
        name = header_id(raw) or raw
    except ValueError:  # 写错的 utf-8'' 值、带控制字符：照原样的值算，不为此回 400
        name = raw
    safe = _SESSION_ID.sub("_", name)
    if name == raw and raw.isascii() and len(safe) <= 80:
        return safe
    digest = hashlib.sha1(name.encode("utf-8", "surrogatepass")).hexdigest()[:8]
    return f"{safe[:64]}-{digest}"


MAX_EMBED_INPUTS = 2048  # 与 OpenAI 的上限相同
# 一个会话写不进去、留着重试的写回最多这么多次、这么大（文字与图片 data URL 的字符数，
# evidence.payload_size）：长时间故障而调用方一直在说话时，超出的丢掉最早的，不让内存一直长
MAX_UNSAVED = 100
MAX_UNSAVED_BYTES = 32 * 1024 * 1024
# 为腾出名额而停放的会话（见 MemoryProxy._make_room）最多记这么多个（每个空间各自的
# CUEMEM_MAX_OPEN_SESSIONS 之外，整个进程合计）：再多时停放得最多的那个令牌（没有令牌时是空间）
# 最早停放的那个照闲置结束交给抽取。
# 停放的会话照旧进行中（数据库里的进行中标记与 MemorySystem 的登记都留着），每个只占一个键与
# 一个时间
PARKED_KEPT = 4096
# 估计 token 数（_rough_tokens）时一张 data URL 的图片算这么多个：各家按分辨率算，几百到两千多
IMAGE_TOKENS = 1000
# 不认识的模型名在警告、400 的出错与 MemoryProxy._warned 里最多写这么多个字符（见 _short）
MODEL_NAME_SHOWN = 200
MODEL_NAMES_WARNED = 1000  # 记过警告的模型名最多这么多个，之后的新名字不再警告
RECALL_WARNED = 1000  # 记着"想起失败已经警告过"的（空间，出错类型）最多这么多个（_warn_recall）


def _short(value: Any, shown: int = MODEL_NAME_SHOWN) -> str:
    """请求里的模型名写进日志、出错与 _warned 之前：超过 shown 个字符的只留开头，加 "…"。
    名字是调用方写的，最长能到请求体的上限（第十轮体检 Q6）。403 里的用户与 Agent 也这样写。"""
    text = value if isinstance(value, str) else str(value)
    return text if len(text) <= shown else text[:shown] + "…"


def _now() -> datetime:
    """现在（服务器本地时间）：每日预算的“今天”与到零点还有多久。单独写出来，测试里换掉。"""
    return datetime.now()


class ProxyError(Exception):
    """请求不能转发：状态码与 OpenAI 格式的出错（{"error": {...}}），不碰记忆、不调用上游。"""

    def __init__(
        self,
        status: int,
        message: str,
        *,
        kind: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = {"error": {"message": message, "type": kind, "param": param, "code": code}}
        self.headers = dict(headers or {})

    def response(self) -> JSONResponse:
        return _JSON(self.body, self.status, self.headers)


@dataclass
class Unsaved:
    """没写进记忆的一次写回：消息、当时的时间（重试时照这个时间写），与当时这个空间删过几次发言
    （MemoryDB.turn_epoch：之后遗忘过就不再写，它们是遗忘之前说的）。"""

    messages: list[dict[str, Any]]
    when: datetime
    epoch: int
    size: int = 0  # evidence.payload_size(messages)


@dataclass
class Kept:
    """一个会话最近一次想起的结果，留给这一轮的后续请求（工具调用的后续，见 _last_user）再用。

    digest：注入的那句用户消息写回时的样子（stored_text(_storable(...))，与 _in_context 的
    比对相同）的 SHA-256：调用方重发的还是这一句才再用。anchor：这句用户消息在 messages 里的
    位置，也要相同：一轮的工具循环里它不变；每个请求都以助手消息结尾的调用方（续写前缀）
    之后一轮说了同样的话时位置不同，重新想起（第十轮体检 Q4；以前再用上一轮的证据块）。
    epoch：想起之前这个空间删过几次发言
    （MemoryDB.turn_epoch）：之后遗忘过就不再用，重新想起。block 为空的也留着（没有画像的 L0
    不用再想一遍）。证据块里的相对时间与它一起不变：再放进去的要与第一次逐字节相同。期间后台
    抽取出的新事实、刚过期的事实不会进来，最多留到会话结束（idle_minutes）。"""

    digest: str
    block: str
    level: str
    reasons: list[str]
    recalled: int
    epoch: int
    anchor: int
    abstained: bool = False
    rollup_items: int = 0
    high_res: bool = False
    conflict_count: int = 0


@dataclass
class Run:
    """进行中的会话（一段对话）。

    unsaved：写回失败（向量接口暂时不可用等，见 write.online.worth_retrying）、留着重试的写回，
    按先后排。之后每次写回这个会话时先写它们，会话结束（空闲、开了新的一段、close_all）之前
    再试一次，还是写不进去才丢掉、记警告。在线写入要么全写、要么不写（R1），以前丢下它们就永远
    丢了：之后的请求只写各自最后一句用户消息。最多留 MAX_UNSAVED 次、MAX_UNSAVED_BYTES
    （unsaved_bytes 是它们的 size 之和），超出时丢掉最早的、记警告（MemoryProxy._trim）。

    kept：最近一次想起的结果（见 Kept），一个会话只留一份，随 Run 一起没有（空闲结束、停放、
    调用方开了新的一段、重启）。

    busy：这个会话还没答完的请求数（从 _run 到 MemoryProxy._release：在等上游的回答、流还没
    读完），由 MemoryProxy._lock 保护；不是 0 的会话不停放（_make_room）。ended：已经交给
    _finish（由 lock 保护）：之后才到的写回只写一次，写不进去就丢掉、记警告（见 _write_back）。"""

    space: str
    session_id: str
    last_seen: float
    lock: threading.Lock = field(default_factory=threading.Lock)
    user_id: str | None = None
    agent_id: str | None = None
    unsaved: list[Unsaved] = field(default_factory=list)
    unsaved_bytes: int = 0
    kept: Kept | None = None
    busy: int = 0
    ended: bool = False
    warned: bool = False  # 留着重试的写回已经记过警告（MemoryProxy._save），都写进去之后再记
    forget0: int = 0  # 开始时这个空间的 forget_epoch（收尾的 trace 要不要写，见 _finish）
    # 停放的名额算在谁头上（MemoryProxy._holder）：开这个会话的令牌，没有令牌时是空间
    holder: tuple[str, str] = ("", "")

    def keep(self, unsaved: Unsaved) -> None:
        self.unsaved.append(unsaved)
        self.unsaved_bytes += unsaved.size

    def drop(self, count: int = 1) -> None:
        """丢掉最早的 count 次写回。"""
        self.unsaved_bytes -= sum(u.size for u in self.unsaved[:count])
        del self.unsaved[:count]
        if not self.unsaved:
            self.warned = False


@dataclass
class Turn:
    """一次请求在记忆侧的准备结果。"""

    space: str | None  # None：不碰记忆，原样转发
    user_id: str | None = None
    agent_id: str | None = None
    run: Run | None = None
    # 要写回的用户消息（OpenAI 格式）；后续请求（见 _last_user）没有，只写回回答
    write_user: dict[str, Any] | None = None
    anchor: int | None = None  # 最后一句用户消息在 messages 里的位置：证据块放进这一句
    level: str = "none"
    reasons: list[str] = field(default_factory=list)
    recalled: int = 0  # 注入的记忆条数（画像、事实、对话片段）
    block: str = ""  # 注入的证据块
    abstained: bool = False  # 低相似度弃权门控生效时 True
    rollup_items: int = 0  # v0.13：聚合账本条目数（>0 时在响应头 X-CueMem-Rollup-Items 暴露）
    high_res: bool = False  # v0.13：Top-1 视觉高分再感知生效时 True（响应头 X-CueMem-High-Res）
    conflict_count: int = 0  # v0.14：未对账事实冲突数（>0 时在响应头 X-CueMem-Conflicts 暴露）
    epoch: int | None = None  # 想起之前这个空间删过几次发言（MemoryDB.turn_epoch，见 _write_back）
    released: bool = False  # 这次请求已经从 run.busy 里减掉（MemoryProxy._release）
    spec: ModelSpec | None = None  # 转发用的模型（目录里的一项）与它在账本里的别名（_meter）
    alias: str = ""
    # 令牌写了 max_daily_tokens 时它的名字与预算（_meter 按名字累计，见模块说明）；否则 None
    key: str | None = None
    budget: int | None = None
    rough: int = 0  # 转发的请求体估计的 token 数（_rough_tokens），流被调用方停下时用（_Relay）
    # 这次请求的 trace（见模块说明的"trace 与日志"）：不放进 start_trace 的上下文变量（检索与
    # 写入照旧各写各的 retrieve、append），由 _release 写；forget0 是开始时的 forget_epoch
    trace: Trace | None = None
    forget0: int = 0


class MemoryProxy:
    def __init__(
        self,
        system: MemorySystem,
        *,
        default_user: str | None = None,
        role: str = "agent",
        mode: RecallMode = "auto",
        idle_minutes: float = 30.0,
        unknown_model: UnknownModel | None = None,
        silent_l0: bool | None = None,
        min_confidence: float | None = None,
        minimal_framing: bool | None = None,
        http_client: httpx2.Client | None = None,
        clock: Callable[[], float] = time.monotonic,
        max_open_runs: int | None = None,
    ) -> None:
        self.system = system
        # 一个记忆空间同时进行中的会话数的上限（见 _make_room）；不给时读 CUEMEM_MAX_OPEN_SESSIONS
        self.max_open_runs = max_open_runs if max_open_runs is not None else open_session_limit()
        self.memory = Memory.from_system(system)
        self.default_user = default_user
        self.role = role
        self.mode: RecallMode = mode
        self.idle_s = idle_minutes * 60
        # 不认识的模型：不给时照配置（proxy.unknown_model，默认 remap）
        proxy_cfg = system.settings.proxy
        self.unknown_model: UnknownModel = unknown_model or proxy_cfg.unknown_model
        self.silent_l0: bool = proxy_cfg.silent_l0 if silent_l0 is None else silent_l0
        self.min_confidence: float | None = (
            proxy_cfg.min_confidence if min_confidence is None else min_confidence
        )
        self.minimal_framing: bool = (
            proxy_cfg.minimal_framing if minimal_framing is None else minimal_framing
        )
        # /v1/embeddings 直接用里面的向量器：调用方的文本不是记忆，不写进向量缓存（遗忘清不到）
        embedder = system.embedder
        self._embedder: TextEmbedder = (
            embedder.inner if isinstance(embedder, CachedEmbedder) else embedder
        )
        self._http = http_client or httpx2.Client(timeout=300.0)
        self._clock = clock
        self._runs: dict[tuple[str, str | None], Run] = {}
        # 停放的会话（_make_room）：键 -> (会话 ID, 最后一次请求的时间, 算在谁头上)，按停放的先后
        self._parked: OrderedDict[tuple[str, str | None], tuple[str, float, tuple[str, str]]] = (
            OrderedDict()
        )
        self._adopted: set[str] = set()  # 接手过崩溃前留下的会话的空间
        self._warned: set[str] = set()  # 已经警告过的不认识的模型名
        # （令牌的名字，日期）-> 这个进程替它转发的 token 数（只有写了 max_daily_tokens 的令牌）
        self._spent: dict[tuple[str, str], int] = {}
        # 已经记过警告的想起失败（空间，出错的类型）：同一种只记一次，想起成功之后再记（_evidence）
        self._recall_warned: set[tuple[str, str]] = set()
        self._lock = threading.Lock()
        # 这个进程丢掉的写回数（write_backs，/health 的 write_backs_dropped）。自己的一把小锁：
        # 丢的地方拿着 run.lock，不能再去拿 self._lock（顺序是先 self._lock、后 run.lock）
        self._dropped = 0
        self._dropped_lock = threading.Lock()
        # 每挡回一个请求（429）通知一次，参数是原因（open_sessions、spaces、budget）。默认 None；
        # 开了 /metrics 的应用把它设成 Metrics.throttled（api/metrics.py）
        self.on_throttle: Callable[[str], None] | None = None
        system.start_worker()  # 会话结束后的抽取在后台完成

    # ---------- 请求 ----------

    def models(self) -> dict[str, Any]:
        """GET /v1/models：目录里供应商的 Key 已设置的别名（_available_aliases），加上向量模型。"""
        catalog = self.system.settings.models
        available = set(self._available_aliases())
        data = [
            {"id": alias, "object": "model", "created": 0, "owned_by": spec.provider}
            for alias, spec in catalog.items()
            if alias in available
        ]
        cfg = self.system.settings.embedding  # /v1/embeddings 的模型
        owner = cfg.provider if cfg.backend in ("dashscope", "openai") else "cuemem"
        data.append({"id": self._embedder.name, "object": "model", "created": 0, "owned_by": owner})
        return {"object": "list", "data": data}

    def complete(
        self,
        body: dict[str, Any],
        headers: Mapping[str, str],
        principal: Principal | None = None,
    ) -> tuple[int, dict[str, Any], dict[str, str]]:
        """非流式：返回（状态码，响应体，附加响应头）。上游出错时原样返回（连同它的
        Retry-After）、不写记忆；连不上或超时时回 OpenAI 格式的 502 / 504。
        principal：请求的令牌，用户在它的作用域之外时 ProxyError（403）；None 不限制。"""
        turn, upstream, url, auth = self._prepare(body, headers, principal)
        try:  # 这次请求怎么结束都算答完了（见 _release）
            extra = _headers(turn, upstream["model"])
            started = time.perf_counter()
            try:
                response = self._http.post(url, json=upstream, headers=auth)
            except httpx2.TransportError as exc:
                status, error = _unreachable(exc)
                return status, error, extra
            data = _json(response)
            if response.status_code == 200:
                # 没有用户、不碰记忆的请求也记：花的同样是服务端的 Key
                self._meter(turn, _usage(data), (time.perf_counter() - started) * 1000)
                self._write_back(turn, _answer_text(_first_message(data).get("content")))
                return 200, data, extra
            return response.status_code, data, {**extra, **_retry_headers(response)}
        finally:
            self._release(turn)

    def stream(
        self,
        body: dict[str, Any],
        headers: Mapping[str, str],
        principal: Principal | None = None,
    ) -> tuple[int, Iterator[bytes], dict[str, str]]:
        """流式：先拿到上游的状态码，再把 SSE 原样转发；流读完后写回回答。

        状态码是 200 时返回的迭代器（_Relay）要么读完，要么调用 close()：它占着上游的连接，
        中途不要的（客户端断开、用户停下）只写回用户的话；上游中途出错时什么也不写。
        上游一开始就出错时与非流式相同。"""
        turn, upstream, url, auth = self._prepare(body, headers, principal)
        # 返回 _Relay 时请求还没答完（它结束时 _release）；别的出口在这里就答完了
        try:
            if turn.trace is not None:
                turn.trace.attrs["stream"] = True
            # 有每日预算的令牌：流里要有用量才数得了。调用方没要时代理替它要，多出来的那个只有
            # 用量的块不转给它（_Relay）；没有预算的令牌照旧逐字节不变
            options = upstream.get("stream_options")
            asked = turn.budget is not None and not (
                isinstance(options, dict) and options.get("include_usage") is True
            )
            if asked:
                kept = options if isinstance(options, dict) else {}
                upstream["stream_options"] = {**kept, "include_usage": True}
            if turn.budget is not None:
                turn.rough = _rough_tokens(upstream)
            request = self._http.build_request("POST", url, json=upstream, headers=auth)
            extra = _headers(turn, upstream["model"])
            started = time.perf_counter()
            try:
                response = self._http.send(request, stream=True)
            except httpx2.TransportError as exc:
                status, error = _unreachable(exc)
                self._release(turn)
                return status, iter([json.dumps(error).encode()]), extra
            if response.status_code != 200:
                try:
                    content = response.read()
                finally:
                    response.close()
                self._release(turn)
                return response.status_code, iter([content]), {**extra, **_retry_headers(response)}
            return 200, _Relay(self, turn, response, started, drop_usage_chunk=asked), extra
        except BaseException:
            self._release(turn)
            raise

    def respond(
        self,
        body: dict[str, Any],
        headers: Mapping[str, str],
        principal: Principal | None = None,
    ) -> tuple[int, dict[str, Any], dict[str, str]]:
        """/v1/responses 的子集（见模块说明）：换成 Chat Completions，走 complete 同样的想起、注入、
        转发与写回，再把回答写成 Responses 的格式。不支持的参数报 ProxyError（501）。"""
        status, data, extra = self.complete(_responses_to_chat(body), headers, principal)
        if status != 200:  # 上游的出错原样返回（OpenAI 两种接口的出错格式相同）
            return status, data, extra
        return status, _chat_to_response(body, data, extra["X-CueMem-Model"]), extra

    def respond_stream(
        self,
        body: dict[str, Any],
        headers: Mapping[str, str],
        principal: Principal | None = None,
    ) -> tuple[int, Iterator[bytes], dict[str, str]]:
        """/v1/responses 的流式（stream: true）：换成流式的 Chat Completions 走 stream 同样的想起、
        注入、转发与写回，上游的每一块换成 Responses 的事件（见 _ResponsesRelay）。返回值与
        stream 相同：状态码不是 200 时是上游（或连不上时）的 JSON 出错，原样返回。

        只有这条路替调用方写 stream_options.include_usage：Responses 的结束事件里要有用量，
        用量账本也由此记得了；/v1/chat/completions 的请求照旧逐字节不变。"""
        chat = _responses_to_chat({key: value for key, value in body.items() if key != "stream"})
        chat["stream"] = True
        chat["stream_options"] = {"include_usage": True}
        status, chunks, extra = self.stream(chat, headers, principal)
        if status != 200 or not isinstance(chunks, _Relay):
            return status, chunks, extra
        try:
            return 200, _ResponsesRelay(chunks, body, extra["X-CueMem-Model"]), extra
        except BaseException:
            chunks.close()  # 上游的流已经开着：包装没建成也要关掉它、放开这一轮
            raise

    def embeddings(self, body: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        """/v1/embeddings：交给配置里的向量模型（文档向量，不加查询指令）。返回（响应体，响应头）。"""
        embedder = self._embedder
        name = embedder.name  # 实际用的模型（离线的 hash 后端也照实写）
        self._check_model(body.get("model"), {name, self.system.settings.embedding.model}, name)
        texts = _embedding_input(body.get("input"))
        dimensions = body.get("dimensions")
        if dimensions is not None and dimensions != embedder.dim:
            raise ProxyError(400, f"{name} returns {embedder.dim} dimensions.", param="dimensions")
        encoding = body.get("encoding_format") or "float"
        if encoding not in ("float", "base64"):
            raise ProxyError(
                400, "encoding_format must be float or base64.", param="encoding_format"
            )
        try:
            batch = embedder.embed(texts, "document")
        except EmbeddingAPIError as exc:  # 向量器自己已经按退避重试过
            # 状态码与 HTTP 接口相同（api/failures.py）：限流 429、暂时不可用 503 带 Retry-After，
            # 余额不足 402，超时 504，别的 502
            failure = provider_failure(exc)
            assert failure is not None  # 向量接口的出错都有对应的状态码
            raise ProxyError(
                failure.status,
                str(exc),
                kind=_ERROR_TYPES.get(failure.kind, "upstream_error"),
                code=failure.kind,
                headers={"Retry-After": failure.retry_after} if failure.retry_after else None,
            ) from exc
        data = [
            {"object": "embedding", "index": i, "embedding": _vector(row, encoding)}
            for i, row in enumerate(batch.dense)
        ]
        usage = {"prompt_tokens": batch.tokens, "total_tokens": batch.tokens}
        return (
            {"object": "list", "data": data, "model": name, "usage": usage},
            {"X-CueMem-Model": name},
        )

    # ---------- 会话 ----------

    def close_idle(self) -> int:
        """空闲超过 idle_minutes 的会话（包括停放的，见 _make_room）交给后台抽取；返回关掉的
        会话数。"""
        now = self._clock()
        with self._lock:
            stale = [k for k, r in self._runs.items() if now - r.last_seen >= self.idle_s]
            runs = [self._runs.pop(k) for k in stale]
            parked = [k for k, (_, seen, _) in self._parked.items() if now - seen >= self.idle_s]
            runs += [self._unpark(k) for k in parked]
        for run in runs:
            self._finish(run)
        return len(runs)

    def open_runs(self) -> int:
        """内存里进行中的会话数（不含停放的，见 parked_runs）。"""
        with self._lock:
            return len(self._runs)

    def write_backs(self) -> tuple[int, int]:
        """（留着等重试的写回数，这个进程启动以来丢掉的写回数），/health 用（第十轮体检 Q12）：
        向量接口故障时请求照常 200，写回留在内存里（每个会话最多 MAX_UNSAVED 次），进程退出时
        再试一次、还写不进去就丢了；以前两个探活都看不出来。只拿 self._lock，不拿会话的锁
        （它在写回的网络调用期间一直被持有，/health 在事件循环上）。停放的会话没有留着的写回
        （见 _make_room）。"""
        with self._lock:
            waiting = sum(len(run.unsaved) for run in self._runs.values())
        with self._dropped_lock:
            return waiting, self._dropped

    def _count_dropped(self, count: int = 1) -> None:
        with self._dropped_lock:
            self._dropped += count

    def parked_runs(self) -> int:
        """停放的会话数（见 _make_room）。"""
        with self._lock:
            return len(self._parked)

    def close_all(self) -> None:
        with self._lock:
            runs = list(self._runs.values())
            self._runs.clear()
            runs += [self._unpark(k) for k in list(self._parked)]
        for run in runs:
            self._finish(run)

    def _unpark(self, key: tuple[str, str | None]) -> Run:
        """取走一个停放的会话（调用方持有 self._lock），还原成 Run 交给 _finish：它没有留着的
        写回，也没有还没答完的请求（这样的会话不停放，见 _make_room），_finish 只是把它交给
        抽取。"""
        sid, seen, _ = self._parked.pop(key)
        return Run(key[0], sid, seen)

    def _finish(self, run: Run) -> None:
        """会话结束：没写进去的写回最后再写一次（见 Run），再交给后台抽取。"""
        # 没有请求的收尾：这里丢掉的、写不进去的记在 proxy_close 的 trace 里，有事件才写
        trace = Trace("proxy_close", space=run.space, session=run.session_id)
        with run.lock:
            run.ended = True  # 之后才到的写回（这个会话还有请求没答完）不再留着，见 _write_back
            self._save(run, final=True, trace=trace)
        if trace.events:
            self.system.write_note(trace, since=run.forget0, wait=True)
        self.system.close_session(run.space, run.session_id)

    def _run(
        self,
        space: str,
        explicit: str | None,
        *,
        fresh: bool = False,
        user_id: str | None = None,
        agent_id: str | None = None,
        principal: Principal | None = None,
    ) -> Run:
        """这次请求属于哪个会话。fresh：请求里没有之前的对话（调用方开始了新的一段），
        没指定会话时结束上一段、开新的一段——会话的边界跟着调用方的对话走。user_id、agent_id：
        这个空间是谁的（space_for 的参数，写回时用）。principal：请求的令牌，停放的名额算在它
        头上（见 _make_room）。"""
        now = self._clock()
        holder = self._holder(space, principal)
        self.close_idle()
        self._adopt(space, explicit)
        key = (space, explicit)
        ended: list[Run] = []
        counted: Run | None = None
        try:
            with self._lock:
                run = self._runs.get(key)
                if run is not None and fresh and explicit is None:
                    ended.append(self._runs.pop(key))
                    run = None
                # 停放的会话（_make_room）：接着用原来的会话 ID，没交给过抽取；没指定会话、调用方
                # 开始了新的一段时与进行中的相同，先结束它
                parked = self._parked.pop(key, None) if run is None else None
                if parked is not None and fresh and explicit is None:
                    ended.append(Run(space, parked[0], parked[1]))
                    parked = None
                if run is None:
                    try:
                        evicted = self._make_room(space, holder)
                    except ProxyError:
                        # 第八轮复审：腾不出名额（429）时停放的会话放回去，照旧由 close_idle、
                        # close_all 交给抽取；以前它两边都不在，一直进行中
                        if parked is not None:
                            self._parked[key] = parked
                        raise
                    if evicted is not None:
                        ended.append(evicted)
                    when = datetime.now()
                    sid = (
                        parked[0]
                        if parked is not None
                        else explicit or sortable_session_id("proxy", when)
                    )
                    run = Run(space, sid, now, user_id=user_id, agent_id=agent_id, holder=holder)
                    run.forget0 = self.system.forget_epoch(space)
                    self._runs[key] = run
                    # 进行中：每轮照常写入，但不抽取（停放过的会话还开着，open_session 什么也不做）
                    self.system.open_session(space, sid)
                run.last_seen = now
                # 这次请求答完之前（_release）这个会话不停放。与登记在同一次持锁里：否则别的
                # 线程可以在两者之间把它停放
                run.busy += 1
                counted = run
        finally:  # 已经取走、要结束的会话 429 时也交给抽取
            try:
                for done in ended:
                    self._finish(done)
            except BaseException:
                if counted is not None:  # 这次请求到此为止：没有 Turn 来 _release
                    with self._lock:
                        counted.busy -= 1
                raise
        return run

    def _release(self, turn: Turn) -> None:
        """这次请求答完了（回答写回了、上游出错、流读完或被关掉、中途抛了异常）：每个请求在每个
        出口正好调用一次，重复调用什么也不做。会话的 busy 减一，last_seen 记成现在：空闲从回答
        结束算起，不是从请求开始——刚答完一个长回答的会话不会马上被当成最久没有请求的那个
        停放，也不会马上因为闲置被结束。第九轮体检 P8。"""
        run = turn.run
        if run is None or turn.released:
            return
        turn.released = True
        with self._lock:
            run.busy -= 1
            run.last_seen = self._clock()
        self._write_trace(turn)

    def _write_trace(self, turn: Turn) -> None:
        """请求答完时写它的 trace（一行，名字 proxy）。只是照常想起（没有再用留着的证据块）的
        请求不写：那次检索自己的 retrieve trace 里都有，不为每个请求多写一行。空间在请求期间被
        删掉、现在还是空的也不写（MemorySystem.write_note）；这个空间正在遗忘时等它做完（写回
        本来也要等）。不抛出。"""
        trace = turn.trace
        if trace is None:
            return
        try:
            plain = [e for e in trace.events if e["kind"] == "proxy_recall" and not e.get("reused")]
            if len(plain) == len(trace.events):
                return
            trace.attrs.update(level=turn.level, recalled=turn.recalled, model=turn.alias)
            self.system.write_note(trace, since=turn.forget0, wait=True)
        except Exception:
            logger.debug("The trace of a proxy request was not written", exc_info=True)

    @staticmethod
    def _note(trace: Trace | None, kind: str, **data: Any) -> None:
        """往请求的 trace 记一个事件（没有 trace 时什么也不做）。data 里只有计数、档位与出错的
        类型：不放提问、回答、记忆 ID 与出错的原文（遗忘按内容找不到事件里的它们）。"""
        if trace is not None:
            trace.add_event(kind, **data)

    def _throttled(self, reason: str) -> None:
        if self.on_throttle is not None:
            self.on_throttle(reason)

    @staticmethod
    def _holder(space: str, principal: Principal | None) -> tuple[str, str]:
        """停放的会话算在谁头上：限定作用域的令牌按令牌的名字，管理令牌与不鉴权时按空间
        （分不出是谁）。"""
        if principal is None or principal.admin:
            return ("space", space)
        return ("key", principal.name)

    def _make_room(self, space: str, holder: tuple[str, str]) -> Run | None:
        """_run 开新会话之前（调用方持有 self._lock）：这个空间内存里进行中的会话没到 max_open_runs
        个时 None；到了时把其中最久没有请求、没有留着重试的写回、没在写回、也没有请求还没答完
        （busy）的那个停放，没有这样的会话时 ProxyError 429。以前不限：调用方每换一个
        X-CueMem-Session 就多一个会话，故障期间每个会话还能留 MAX_UNSAVED_BYTES 的写回，内存跟着
        会话数一直长。

        停放只丢掉内存里的 Run，只记下会话 ID 与最后一次请求的时间（_parked）。它没有留着的
        写回，也没有请求还没答完，丢掉才不丢东西。第九轮体检 P8：以前不看有没有请求在等上游的
        回答（会话的锁只在写回时持有）：等着长回答或流式回答的会话也会被停放，它的写回之后写不
        进去时留在一个谁也找不到的 Run 上，下一次请求、close_idle、close_all 新建的 Run 里没有
        它，这一轮不声不响地丢了；同一个会话还有了两个 Run、两把锁，写回不再按顺序。
        停放的会话照旧进行中：不交给抽取，数据库里的进行中标记与 MemorySystem 的登记
        都留着（巩固照旧跳过它，崩溃后照旧由 adopt_open 接手）。调用方再用这个会话时接着写，
        闲置太久时由 close_idle 交给抽取，退出时由 close_all。第八轮体检 P1：以前这里直接结束它
        （交给抽取），调用方回来接着写时会话又打开、长了，下次结束时整个空间重放
        （Consolidator._replay_regrown）：一个用户的并行会话多于上限时每次腾名额都重放一遍。
        停放的会话超过 PARKED_KEPT 个时返回停放得最多的那一方（holder，见 _holder）最早停放的那个
        （调用方结束它，交给抽取；一样多时先算这次请求的这一方）。第十轮体检 Q6：以前是整个进程
        最早停放的那个，不管是谁的——一个令牌不停地换会话名就能把别的用户停放的会话一个个挤出去，
        各自提前结束（回来接着写时整个空间重放）。只结束自己最早的也不行：先停满 PARKED_KEPT 个的
        令牌让别人每停放一个就结束一个。第十轮复审：按令牌数而不是按空间数——用户写成通配的令牌
        （后端服务的那种）把停放的会话摊在许多空间里、每个空间一两个时，按空间数最多的反而是只有
        几个停放会话的别的用户。停放的会话算在开它的那个令牌头上。"""
        mine = [k for k, r in self._runs.items() if r.space == space]
        if len(mine) < self.max_open_runs:
            return None
        idle = [
            k
            for k in mine
            if not self._runs[k].unsaved
            and not self._runs[k].lock.locked()
            and self._runs[k].busy == 0
        ]
        if not idle:
            self._throttled("open_sessions")
            raise ProxyError(
                429,
                f"This user already has {len(mine)} open memory sessions (the limit is "
                f"{self.max_open_runs}, set by {MAX_OPEN_SESSIONS_ENV}) and none can be ended "
                "now: retry later.",
                kind="rate_limit_error",
                code="rate_limited",
                headers={"Retry-After": "60"},
            )
        oldest = min(idle, key=lambda k: self._runs[k].last_seen)
        run = self._runs.pop(oldest)
        self._parked[oldest] = (run.session_id, run.last_seen, run.holder)
        if len(self._parked) > PARKED_KEPT:
            held = Counter(parked[2] for parked in self._parked.values())
            top = max(held.values())
            most = holder if held[holder] == top else next(h for h, n in held.items() if n == top)
            return self._unpark(next(k for k, parked in self._parked.items() if parked[2] == most))
        return None

    def _adopt(self, space: str, explicit: str | None) -> None:
        """这个进程第一次碰到这个空间：之前的进程崩溃时还在进行中的会话（正常退出时 close_all
        已经交出去了）交给后台抽取。调用方指定的会话除外：它马上要接着写。"""
        with self._lock:
            if space in self._adopted:
                return
            self._adopted.add(space)
        self.system.adopt_open(space, keep=[explicit] if explicit else [])

    # ---------- 内部 ----------

    def _prepare(
        self, body: dict[str, Any], headers: Mapping[str, str], principal: Principal | None
    ) -> tuple[Turn, dict[str, Any], str, dict[str, str]]:
        # 先认模型与令牌的用量限制：被拒绝的请求不开会话、不检索
        try:
            upstream, url, auth, spec, alias = self._upstream(body, principal)
        except ProxyError as exc:
            if exc.status == 503:  # 缺 Key 排在令牌的作用域之后：越权的请求照旧先 403
                self._identity(body, headers, principal)
            raise
        budget = self._check_budget(principal)
        turn = self._recall(body, headers, principal)
        turn.spec, turn.alias = spec, alias
        if principal is not None and budget is not None:
            turn.key, turn.budget = principal.name, budget
        if turn.anchor is not None and turn.block:
            # 放进最后一句用户消息；它之后的消息（工具调用与结果等）原样接在后面。请求以用户
            # 消息结尾时后面没有东西，与以前逐字节相同
            messages, cut = upstream["messages"], turn.anchor + 1
            tag = "user_memory_context" if self.minimal_framing else "memory"
            try:
                upstream["messages"] = (
                    inject_evidence(messages[:cut], turn.block, tag=tag) + messages[cut:]
                )
            except BaseException:
                self._release(turn)
                raise
        return turn, upstream, url, auth

    def _identity(
        self, body: dict[str, Any], headers: Mapping[str, str], principal: Principal | None
    ) -> tuple[str | None, str | None, str | None]:
        """请求的用户、Agent 与它们的记忆空间（没有用户时都是 None：不碰记忆）。ID 不是字符串、
        超过 sdk.MAX_ID_CHARS 个字符时 ProxyError（400），用户不在令牌的作用域里时 403，都在开
        会话、检索与转发之前。第十轮体检 Q7：以前不限长度（1 MiB 的 user 每个请求让数据库长
        16 到 30 MB），管理令牌与不鉴权时不是字符串的 user 是 500。"""
        try:  # 不是 ASCII 的 ID：原样的 UTF-8 或 utf-8''<百分号编码>（auth.header_id）
            header_user, agent_id = identity_headers(headers)
        except ValueError as exc:
            raise ProxyError(400, str(exc), param="user") from None
        user_id = header_user or body.get("user") or self.default_user
        if user_id is None:
            return None, agent_id, None
        scoped = principal is not None and not principal.admin  # 管理令牌不限制
        space: str | None = None
        if isinstance(user_id, str) or not scoped:  # 限定作用域的令牌下不是字符串的照旧 403
            try:
                space = space_for(user_id, agent_id)
            except ValueError as exc:  # 出错里只有长度，没有 ID 本身
                raise ProxyError(400, str(exc), param="user") from None
        if principal is not None and scoped and (space is None or not principal.allows(space)):
            raise ProxyError(
                403,
                f"This API key cannot access the memories of user {_short(repr(user_id), 80)}"
                + (f" with agent {_short(repr(agent_id), 80)}" if agent_id else "")
                + ": use a user in its scope (the user field or the X-CueMem-User header).",
                kind="permission_error",
                param="user",
                code="forbidden",
            )
        return user_id, agent_id, space

    def _recall(
        self, body: dict[str, Any], headers: Mapping[str, str], principal: Principal | None
    ) -> Turn:
        user_id, agent_id, space = self._identity(body, headers, principal)
        messages = body.get("messages") or []
        if user_id is None or space is None or not messages:
            return Turn(space=None)
        # 带着用户的请求要读这些消息：形状不对的在这里 400（以前 500）。没有用户的照旧原样转发，
        # 由上游判断；内容块形状不对的也交给上游（message_text 等跳过它们）
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise ProxyError(400, "messages must be a list of message objects.", param="messages")
        anchor, follow_up = _last_user(messages)
        held = spaces_over_cap(principal, space, self.system.db.space_ids)
        if held is not None and principal is not None:  # 令牌的 max_spaces（api/auth.py）
            self._throttled("spaces")
            raise ProxyError(
                429,
                space_cap_message(principal, held),
                kind="rate_limit_error",
                code="rate_limited",
                headers={"x-should-retry": "false"},  # 等也没用：要删空间或调高上限
            )
        # 新的空间、本地向量库又没有余量建它：在开会话、转发之前 503，不让这一轮写不进去。空间的
        # 第一张图片要另建图片集合，同样先查（第九轮体检 P3）：以前转发、回答之后写回才失败。
        # 图片在要写回的那句用户消息里（后续请求不写用户消息）
        try:
            self.system.vectors.check_room(
                space, images=not follow_up and self._stores_image(messages[anchor])
            )
        except VectorStoreFullError as exc:
            raise ProxyError(
                503,
                exc.for_client(),
                kind="server_error",
                code="capacity",
                headers={"x-should-retry": "false"},  # 要运营者处理，自动重试也一样
            ) from exc
        explicit = headers.get("x-cuemem-session")
        session = _session_name(explicit) if explicit else None
        # 之前的消息：新的一轮里是最后一句用户消息之前的（它后面的系统消息不算），后续请求照旧
        before = messages[:-1] if follow_up else messages[:anchor]
        earlier = [m for m in before if m.get("role") in ("user", "assistant")]
        run = self._run(
            space,
            session,
            fresh=not earlier,
            user_id=user_id,
            agent_id=agent_id,
            principal=principal,
        )
        turn = Turn(space=space, user_id=user_id, agent_id=agent_id, run=run)
        turn.trace = Trace("proxy", space=space, session=run.session_id, stream=False)
        turn.forget0 = self.system.forget_epoch(space)
        try:
            self._evidence(turn, run, messages, earlier)
        except BaseException:  # 会话已经记了这次请求（run.busy）：到此为止
            self._release(turn)
            raise
        return turn

    def _evidence(
        self, turn: Turn, run: Run, messages: list[Any], earlier: list[dict[str, Any]]
    ) -> None:
        """_recall 的后一半：给这次请求（turn）想起证据块，或者再用这一轮留着的。"""
        space = run.space
        anchor, follow_up = _last_user(messages)
        if anchor < 0:
            return
        turn.anchor = anchor
        asked = messages[anchor]
        # 后续请求（用户消息之后有助手、工具的消息）只写回回答；后面只有系统消息的是新的一轮
        if not follow_up:
            turn.write_user = asked
            run.kept = None  # 新的一轮：上一轮想起的不再用（这次想不起来时也不用）
        query = message_text(asked.get("content"))
        if not query.strip() or not self.system.db.has_sessions(space):
            return
        digest = _digest(asked)
        epoch = self.system.db.turn_epoch(space)  # 在想起之前记：之后的遗忘都比得出来
        kept = run.kept
        if (
            follow_up
            and kept is not None
            and kept.digest == digest
            and kept.anchor == anchor
            and kept.epoch == epoch
        ):
            # 这一轮已经想起过、之后没有遗忘过：原样再用，不再检索
            turn.level, turn.reasons = kept.level, list(kept.reasons)
            turn.recalled, turn.block, turn.epoch = kept.recalled, kept.block, kept.epoch
            turn.abstained = kept.abstained
            turn.rollup_items = kept.rollup_items
            turn.high_res = kept.high_res
            turn.conflict_count = kept.conflict_count
            self._note(
                turn.trace, "proxy_recall", level=turn.level, recalled=turn.recalled, reused=True
            )
            return
        turn.epoch = epoch
        try:
            evidence = recall_evidence(
                self.system,
                space,
                query,
                mode=self.mode,
                exclude=self._in_context(space, run.session_id, earlier),
                silent_l0=self.silent_l0,
                min_confidence=self.min_confidence,
                minimal_framing=self.minimal_framing,
            )
        except Exception as exc:  # 想不起来不该让这一轮失败：不注入记忆，照常转发
            self._note(turn.trace, "proxy_recall_failed", **error_fields(exc))
            self._warn_recall(space, exc)
            turn.level = "error"
            return
        with self._lock:  # 想起来了：之后再失败时再记警告
            self._recall_warned = {k for k in self._recall_warned if k[0] != space}
        turn.level, turn.reasons = evidence.level, evidence.reasons
        turn.recalled, turn.block = evidence.recalled, evidence.block
        turn.abstained = bool(getattr(evidence, "abstained", False))
        recall_obj = getattr(evidence, "recall", None)
        active_view = (
            recall_obj.view
            if (
                recall_obj is not None
                and not turn.abstained
                and turn.level != "L0"
                and bool(turn.block)
            )
            else None
        )
        turn.rollup_items = (
            len(active_view.rollup.entries)
            if (active_view is not None and active_view.rollup is not None)
            else 0
        )
        turn.high_res = bool(active_view is not None and active_view.high_res_top1)
        turn.conflict_count = len(active_view.conflicts) if active_view is not None else 0
        run.kept = Kept(
            digest,
            turn.block,
            turn.level,
            list(turn.reasons),
            turn.recalled,
            epoch,
            anchor,
            abstained=turn.abstained,
            rollup_items=turn.rollup_items,
            high_res=turn.high_res,
            conflict_count=turn.conflict_count,
        )
        self._note(turn.trace, "proxy_recall", level=turn.level, recalled=turn.recalled)

    def _warn_recall(self, space: str, exc: Exception) -> None:
        """想起失败记一条警告：同一个空间同一种出错只记一次，想起成功之后再失败时再记（与
        ConsolidationWorker._fail 相同）；以前只有响应头 X-CueMem-Level: error。警告里只有出错的
        类型与状态码，完整的出错在 DEBUG。"""
        fields = error_fields(exc)
        what = fields["error"] + (f", status {fields['status']}" if fields["status"] else "")
        with self._lock:
            if len(self._recall_warned) >= RECALL_WARNED:  # 不让它一直长：清空，各自再记一次
                self._recall_warned.clear()
            first = (space, fields["error"]) not in self._recall_warned
            self._recall_warned.add((space, fields["error"]))
        if first:
            logger.warning(
                "CueMem could not recall memories for a proxy request (%s); forwarding without "
                "them.",
                what,
            )
        logger.debug("Proxy recall failed", exc_info=exc)

    def _stores_image(self, message: Any) -> bool:
        """这句消息写回时会不会存图片（要用图片集合）：配了图片库与图片向量、是用户消息、带着
        data URL 的图片（与 _storable 相同：网络图片与本地路径不存，不该因此 503）。"""
        if self.system.media is None or self.system.image_embedder is None:
            return False
        if not isinstance(message, dict) or message.get("role") != "user":
            return False
        content = message.get("content")
        return isinstance(content, list) and any(
            isinstance(block, dict)
            and block.get("type") == "image_url"
            and _image_url(block).startswith("data:")
            for block in content
        )

    def _in_context(self, space: str, session_id: str, earlier: list[dict[str, Any]]) -> list[str]:
        """当前会话里已经原样在请求中的轮（检索时排除，名额留给请求里没有的）。之前的每条消息
        按写回时的样子比对：先过 _storable（只有 data URL 的图片会存下、记作 <image>）。"""
        present = {stored_text(_storable(m)).strip() for m in earlier}
        return in_context_rounds(self.system, space, [session_id], present)

    def _upstream(
        self, body: dict[str, Any], principal: Principal | None = None
    ) -> tuple[dict[str, Any], str, dict[str, str], ModelSpec, str]:
        """请求体 → 上游的请求体、地址与鉴权头，加上转发用的模型（目录里的一项）与记账用的别名
        （请求里写的就是别名时用它，否则是目录里第一个指向这一项的别名）。principal 写了 models、
        max_output_tokens 时按它们查、改（见模块说明）；没写时请求体与以前逐字节相同。"""
        settings = self.system.settings
        spec = self._model(body.get("model"))  # 改用默认模型之后的
        models = principal.models if principal is not None else None
        cap = principal.max_output_tokens if principal is not None else None
        if models is not None:
            # 列出的别名只放行这个别名的一项（连同它的 extra_body）：同一个模型 ID 可以有好几个
            # 别名（deepseek-flash 与打开思考的 deepseek-flash-thinking），以前按模型 ID 一并放行。
            # 列出的是模型 ID、又不是哪个别名时，放行这个 ID 的各项
            aliases = {alias for alias, s in settings.models.items() if s == spec}
            bare = spec.model_id in models and spec.model_id not in settings.models
            if aliases.isdisjoint(models) and not bare:
                raise ProxyError(
                    403,
                    f"This API key may use only these models: {', '.join(models)} "
                    f"(the request resolves to {spec.model_id!r}).",
                    kind="permission_error",
                    param="model",
                    code="forbidden",
                )
        if cap is not None and body.get("n") not in (None, 1):
            raise ProxyError(400, "This API key may request one choice only (n = 1).", param="n")
        provider = settings.providers[spec.provider]
        key = provider.api_key()
        if key is None:
            # 预设叠在默认配置上，目录里还有没设 Key 的供应商的别名（--preset ollama 下的
            # qwen3.8-flash 等）。以前照样转发、不带鉴权头：用户的话连同想起的记忆发给了
            # 没配置 Key 的供应商，再被 401 拒绝。现在在检索、开会话之前 503
            requested = body.get("model")
            named = isinstance(requested, str) and (
                requested in settings.models or requested == spec.model_id
            )
            name = requested if named else spec.model_id  # 改用 agent 角色的模型时写它
            raise ProxyError(
                503,
                f"Model {name!r} needs {provider.api_key_env}, "
                "which is not set on this server. Use one of: "
                f"{', '.join(self._available_aliases())} (see GET /v1/models).",
                kind="server_error",
                param="model",
                code="model_not_available",
                headers={"x-should-retry": "false"},  # 缺的是服务端的配置，重试也一样
            )
        upstream = {k: v for k, v in body.items() if k != "user"}
        upstream["model"] = spec.model_id
        _adapt(upstream, spec, override=models is not None)
        if cap is not None:
            _cap_output(upstream, spec, cap)
        auth = {"Authorization": f"Bearer {key}"} if key else {}
        requested = body.get("model")
        if isinstance(requested, str) and settings.models.get(requested) == spec:
            alias = requested
        else:
            alias = next(alias for alias, s in settings.models.items() if s == spec)
        return upstream, provider.base_url.rstrip("/") + "/chat/completions", auth, spec, alias

    def _model(self, requested: Any) -> ModelSpec:
        """请求的 model → 模型目录里的一项：配置里的别名或模型 ID；没给时是 role 的模型；
        不认识的照 unknown_model 处理（见 _check_model）。"""
        models = self.system.settings.models
        if isinstance(requested, str):
            if requested in models:
                return models[requested]
            for spec in models.values():
                if spec.model_id == requested:
                    return spec
        fallback = models[self.system.settings.roles[self.role].model]
        self._check_model(requested, models.keys(), fallback.model_id)
        return fallback

    def _available_aliases(self) -> list[str]:
        """目录里供应商的 Key 已设置（或不需要 Key）的别名，按字母排。别的别名转发不了（503）。"""
        settings = self.system.settings
        return sorted(
            alias
            for alias, spec in settings.models.items()
            if settings.providers[spec.provider].api_key() is not None
        )

    def _check_model(self, requested: Any, known: Collection[str], used: str) -> None:
        """请求的 model 不在 known 里时：unknown_model 是 reject 时报 400（OpenAI 的
        model_not_found，列出转发得了的别名），否则照旧改用 used，每个模型名记一次警告（响应头
        X-CueMem-Model 写着实际用的模型）。没给 model 的请求不算：没有要求哪个模型。

        模型名是调用方写的：警告、出错与 _warned 里只写它的前 MODEL_NAME_SHOWN 个字符（_short；
        开头相同的两个长名字算一个），_warned 记满 1000 个之后的新名字不再警告。第十轮体检 Q6：
        以前照原样存、照原样写日志（一个名字最长是请求体的上限），记满之后每个请求都再警告
        一次。"""
        if requested is None or (isinstance(requested, str) and requested in known):
            return
        if self.unknown_model == "reject":
            raise ProxyError(
                400,
                f"The model {_short(requested)!r} is not served by this proxy. Use one of: "
                f"{', '.join(self._available_aliases())} (see GET /v1/models).",
                param="model",
                code="model_not_found",
            )
        name = _short(requested)
        full = False
        with self._lock:
            # 调用方乱写的模型名不能让它无限长大：记满之后的新名字不记、也不警告
            first = name not in self._warned and len(self._warned) < MODEL_NAMES_WARNED
            if first:
                self._warned.add(name)
                full = len(self._warned) == MODEL_NAMES_WARNED
        if first:
            logger.warning(
                "Model %r is not in the CueMem model catalog: using %s instead (see the "
                "X-CueMem-Model response header; set proxy.unknown_model to 'reject' to refuse).",
                name,
                used,
            )
        if full:
            logger.warning(
                "%d different unknown model names seen: further ones are not logged (see the "
                "X-CueMem-Model response header).",
                MODEL_NAMES_WARNED,
            )

    def _check_budget(self, principal: Principal | None) -> int | None:
        """令牌的每日预算（max_daily_tokens；没写、管理令牌、不鉴权时 None）。今天已经用到了时
        ProxyError（429，见模块说明）。用掉的取这个进程自己记的与账本里的较大者：账本里有重启
        之前的与别的进程的，账本写不进去时自己记的还在。"""
        if principal is None or principal.admin or principal.max_daily_tokens is None:
            return None
        budget, now = principal.max_daily_tokens, _now()
        day = now.date().isoformat()
        with self._lock:
            used = self._spent.get((principal.name, day), 0)
        try:
            used = max(used, self.system.ledger.key_tokens(principal.name, day))
        except Exception as exc:  # 账本读不了（已经关了等）：按自己记的算
            logger.warning(
                "读不出令牌今天的用量，按这个进程记的算：%s: %s", type(exc).__name__, exc
            )
        if used < budget:
            return budget
        midnight = datetime.combine(now.date() + timedelta(days=1), datetime.min.time())
        self._throttled("budget")
        raise ProxyError(
            429,
            f"This API key has used its daily token budget ({used} of {budget} tokens today). "
            "It resets at midnight, server time.",
            kind="rate_limit_error",
            code="budget_exceeded",
            headers={
                "Retry-After": str(max(1, math.ceil((midnight - now).total_seconds()))),
                "x-should-retry": "false",  # 马上重试也一样：等到第二天，或者请运营者调高预算
            },
        )

    def _meter(
        self, turn: Turn, usage: Usage | None, latency_ms: float, *, estimate: int = 0
    ) -> None:
        """转发出去的一次补全记进用量账本（见模块说明）：角色 proxy；上游没报用量（usage 是
        None）时记 proxy-unmetered 的一行，token 数与成本都是 0。记不进去（账本被别的进程锁着
        等）只记一条警告：回答已经付过钱，照样返回、照样写回。令牌有每日预算（turn.key）时另外
        按令牌累计输入加输出的 token 数：先记在这个进程里，再记进账本的 key_usage；没有用量时
        加 estimate（调用方停下的流的估计数，别的是 0）。"""
        if turn.spec is None:
            return
        if turn.key is not None:
            tokens = usage.input_tokens + usage.output_tokens if usage is not None else estimate
            day = _now().date().isoformat()
            with self._lock:
                for stale in [k for k in self._spent if k[1] != day]:  # 昨天的不用留
                    del self._spent[stale]
                self._spent[(turn.key, day)] = self._spent.get((turn.key, day), 0) + tokens
            try:
                self.system.ledger.add_key_usage(turn.key, day, tokens, unmetered=usage is None)
            except Exception as exc:
                logger.warning(
                    "令牌 %s 的这一次用量没有记进账本（这个进程里照常数着）：%s: %s",
                    turn.key,
                    type(exc).__name__,
                    exc,
                )
        try:
            self.system.llm.account(
                "proxy" if usage is not None else "proxy-unmetered",
                turn.alias,
                turn.spec,
                usage or Usage(),
                latency_ms=latency_ms,
            )
        except Exception as exc:
            logger.warning("代理转发的一次补全没有记进用量账本：%s: %s", type(exc).__name__, exc)

    def _write_back(self, turn: Turn, answer: str | None) -> None:
        """把这一轮写进记忆：用户的话与回答。

        想起之后、写回之前这个空间遗忘过（等上游回答的时候别的调用方删了这个用户的记忆）时，注入了
        记忆的回答不写：它是照想起的记忆写的，可能复述了刚删的内容，写回去下次抽取时又长出来。以前
        写回时才记遗忘次数，比不出这段时间里的遗忘（D-068 记下的剩余限制，流式时这段时间更长）。
        用户的话照写：它不是从记忆来的，与这次遗忘无关时丢掉就再也没有了（之后的请求只写各自最后
        一句用户消息）。没有注入记忆的回答（想起失败、空间里还没有记忆）照写。工具调用的后续请求
        也注入了这一轮的证据块（见 _recall），同样照这条规则：期间遗忘过时它的回答不写。

        这个会话在等上游的时候已经结束了（run.ended：调用方没带会话头又开始了新的一段、闲置太久、
        close_all）：照常写一次，写不进去时不留着——这个 Run 已经没有人会再写它——丢掉、记警告
        （第九轮体检 P8；以前留在它上面，不声不响地丢了）。"""
        if turn.space is None or turn.run is None:
            return
        if answer:
            # 上游把一个字符的两半分在两块里、或者截在半个字符上：照原样存不进去，这一轮连同
            # 用户的话一起丢掉（第十轮体检 Q2）。用户的话不动：_digest 与 _in_context 按原文比对
            answer = _well_formed(answer)
        user = [_storable(turn.write_user)] if turn.write_user is not None else []
        answered = bool(answer and answer.strip())
        if not user and not answered:
            return
        run = turn.run
        with run.lock:  # 同一会话的写回按顺序进行（发言序号只增不减）
            epoch = self.system.db.turn_epoch(run.space)
            messages = list(user)
            if answered and turn.block and turn.epoch is not None and turn.epoch != epoch:
                self._note(turn.trace, "proxy_write_dropped", reason="forgotten", part="answer")
                self._count_dropped()
                logger.info(
                    "CueMem did not store the answer of a request of proxy session %s: memories "
                    "of its user were forgotten while it was in flight.",
                    run.session_id,
                )
            elif answered:
                messages.append({"role": "assistant", "content": answer})
            if not messages:
                return
            run.keep(Unsaved(messages, datetime.now(), epoch, payload_size(messages)))
            self._save(run, final=run.ended, trace=turn.trace)
            self._trim(run, turn.trace)  # 写得进去时先写：只限写完之后还留着的

    def _trim(self, run: Run, trace: Trace | None = None) -> None:
        """留着重试的写回超过 MAX_UNSAVED 次或 MAX_UNSAVED_BYTES 时丢掉最早的（调用方持有
        run.lock）。最新的这一次总留着：单个请求已经由 MAX_BODY_BYTES 限住。"""
        dropped: list[Unsaved] = []
        while len(run.unsaved) > 1 and (
            len(run.unsaved) > MAX_UNSAVED or run.unsaved_bytes > MAX_UNSAVED_BYTES
        ):
            dropped.append(run.unsaved[0])
            run.drop()
            self._count_dropped()
            self._note(trace, "proxy_write_dropped", reason="backlog")
        if dropped:
            logger.warning(
                "CueMem could not store %d message(s) of proxy session %s for a long time and "
                "dropped them (more than %d write-backs or %d bytes were waiting).",
                sum(len(u.messages) for u in dropped),
                run.session_id,
                MAX_UNSAVED,
                MAX_UNSAVED_BYTES,
            )

    def _save(self, run: Run, *, final: bool = False, trace: Trace | None = None) -> None:
        """把这个会话还没写进去的写回按先后写进记忆，各用各自的时间（调用方持有 run.lock）。
        写回失败不影响已经返回给调用方的回答：重试有用的（worth_retrying）这一次与之后的都留着
        （见 Run），final（会话要结束了）时丢掉；重试也没用的只丢这一次，接着写后面的。
        留下来重试时记一条警告（一个会话留着的都写进去之前只记一次；以前要到丢掉时才有日志）。
        trace：事件记在哪条 trace 上（请求的，或会话收尾的 proxy_close）。"""
        while run.unsaved:
            head = run.unsaved[0]
            if head.epoch != self.system.db.turn_epoch(run.space):
                # 之后这个空间遗忘过发言（例如调用方删了这个用户的记忆）：这是遗忘之前说的话
                self._note(trace, "proxy_write_dropped", reason="forgotten")
                logger.info(
                    "CueMem did not store %d message(s) of proxy session %s: memories of its "
                    "user were forgotten after they were said.",
                    len(head.messages),
                    run.session_id,
                )
                run.drop()
                self._count_dropped()
                continue
            try:
                self.memory.add(
                    head.messages,
                    user_id=run.user_id,
                    agent_id=run.agent_id,
                    run_id=run.session_id,
                    timestamp=head.when,
                )
            except Exception as exc:
                keep = worth_retrying(exc) and not final
                error = f"{type(exc).__name__}: {exc}"
                self._note(trace, "proxy_write_failed", **error_fields(exc), kept=keep)
                if keep:
                    if not run.warned:
                        run.warned = True
                        logger.warning(
                            "CueMem kept %d write-back(s) of proxy session %s and will retry "
                            "them with the next request of the session (%s).",
                            len(run.unsaved),
                            run.session_id,
                            error,
                        )
                    return
                lost = run.unsaved if worth_retrying(exc) else [head]
                logger.warning(
                    "CueMem could not store %d message(s) of proxy session %s and dropped "
                    "them (%s).",
                    sum(len(u.messages) for u in lost),
                    run.session_id,
                    error,
                )
                self._count_dropped(len(lost))
                run.drop(len(lost))
                continue
            run.drop()


class _Relay(Iterator[bytes]):
    """把上游的 SSE 一行行原样转发；流怎么结束决定写回什么（D-062：上游出错不写记忆）。

    - 读完（done）：写回用户的话与回答。不要求 [DONE] 或 finish_reason：有的上游不发
      [DONE] 就关流，finish_reason 为 length 的回答也是完整的；
    - 上游中途出错（failed，含流里的 {"error": ...}）：什么也不写，与非流式的出错相同；
    - 调用方中途 close()（stopped，客户端断开、用户停下）：只写回用户的话。半截的回答不算
      回答（调用方下一次请求的历史里有它）；用户的话却要写：之后的请求只写各自最后一句
      用户消息，这句不写就永远丢了。

    用量（MemoryProxy._meter）：流里最后一个带 usage 的块是这次补全的用量。读完与中途停下的
    都记（停下之前的输出也算钱），没见到 usage 的记成没计量的；上游中途出错的只有见到 usage
    才记。有每日预算的令牌中途停下、还没见到 usage 的流按估计数算进预算（见模块说明：用量的块
    在回答之后，不然读完回答就断开的调用方不花预算）。
    drop_usage_chunk：include_usage 是代理替有每日预算的令牌加的（MemoryProxy.stream），
    调用方没要：只有用量的那个块（choices 是空的）照常记，但不转给它，后面的空行也不转。

    写成类而不是生成器：还没开始读就 close() 的生成器不执行收尾，上游的连接一直占着。"""

    def __init__(
        self,
        proxy: MemoryProxy,
        turn: Turn,
        response: httpx2.Response,
        started: float,
        *,
        drop_usage_chunk: bool = False,
    ) -> None:
        self._drop_usage = drop_usage_chunk
        self._dropped = False  # 刚丢掉只有用量的块：它后面的空行也不转
        self._proxy = proxy
        self._turn = turn
        self._response = response
        self._started = started  # 请求发给上游的时刻（time.perf_counter）
        self._usage: Usage | None = None
        self._lines = response.iter_lines()
        self._pieces: list[str] = []
        self._error = False
        self._ended: str | None = None

    def __next__(self) -> bytes:
        if self._ended is not None:
            raise StopIteration
        try:
            line = next(self._lines)
        except StopIteration:
            self._end("failed" if self._error else "done")
            raise
        except BaseException:
            self._end("failed")
            raise
        dropped, self._dropped = self._dropped, False
        if dropped and not line:
            return self.__next__()
        payload = line[5:].strip() if line.startswith("data:") else ""
        if payload and payload != "[DONE]":
            chunk = _sse_json(payload)
            self._error = self._error or bool(chunk.get("error"))
            self._pieces.append(_delta_text(chunk))
            self._usage = _usage(chunk) or self._usage
            if self._drop_usage and chunk.get("choices") == [] and "usage" in chunk:
                self._dropped = True
                return self.__next__()
        return (line + "\n").encode()

    def close(self) -> None:
        self._end("stopped")

    def fail(self) -> None:
        """不再读下去，按上游中途出错收尾（_ResponsesRelay 见到流里的出错就停）。"""
        self._end("failed")

    def _end(self, ended: str) -> None:
        if self._ended is not None:
            return
        self._ended = ended
        try:
            self._response.close()
            answer = "".join(self._pieces)
            if ended != "failed" or self._usage is not None:
                latency_ms = (time.perf_counter() - self._started) * 1000
                rough = 0
                if ended == "stopped" and self._usage is None and self._turn.key is not None:
                    rough = self._turn.rough + _rough_tokens(answer)
                self._proxy._meter(self._turn, self._usage, latency_ms, estimate=rough)
            if ended == "done":
                self._proxy._write_back(self._turn, answer)
                return
            self._proxy._note(
                self._turn.trace, "proxy_stream_incomplete", ended=ended, chars=len(answer)
            )
            if ended == "stopped":
                self._proxy._write_back(self._turn, None)
        finally:  # 流怎么结束都算这次请求答完了（还没开始读就 close() 的也是）
            self._proxy._release(self._turn)


class _ResponsesRelay(Iterator[bytes]):
    """把 _Relay 转发的 Chat Completions 流换成 Responses API 的事件流（只有一条 assistant
    消息、一段 output_text）：

        response.created、response.in_progress、response.output_item.added、
        response.content_part.added、response.output_text.delta（每段文字一个）、
        response.output_text.done、response.content_part.done、response.output_item.done、
        response.completed（回答被截断或被内容审核拦下时是 response.incomplete）

    每个事件是 "event: <type>\ndata: <json>\n\n"，sequence_number 从 0 递增；没有
    "data: [DONE]"（Responses API 没有）。响应与消息的 ID 只生成一次、每个事件里相同：官方 SDK
    的 responses.stream() 见到 ID 变了会报错。结束事件里的 usage 取上游最后一个带 usage 的块，
    上游不报时是 null。推理的内容（reasoning_content）与 n > 1 时别的回答不转。

    流里的 {"error": ...} 或者上游中途断开：发 response.failed 就结束，内层的 _Relay 照上游
    中途出错收尾（什么也不写）。写回与用量都由内层的 _Relay 做，规则与 /v1/chat/completions
    的流式相同；close()（客户端断开、用户停下）一定关掉内层，还没开始读的也是。"""

    def __init__(self, relay: _Relay, body: Mapping[str, Any], model: str) -> None:
        self._relay = relay
        self._body = body
        self._id = f"resp_{uuid.uuid4().hex}"
        self._item_id = f"msg_{uuid.uuid4().hex}"
        self._seen: dict[str, Any] = {"created": int(time.time()), "model": model}
        self._finish: str | None = None
        self._pieces: list[str] = []
        self._sequence = 0
        self._ended = False
        self._part = {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
        self._events: deque[bytes] = deque(
            [
                self._event("response.created", response=self._response("in_progress")),
                self._event("response.in_progress", response=self._response("in_progress")),
                self._event(
                    "response.output_item.added",
                    output_index=0,
                    item={
                        "type": "message",
                        "id": self._item_id,
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                ),
                self._at("response.content_part.added", part=self._part),
            ]
        )

    def __next__(self) -> bytes:
        while not self._events:
            if self._ended:
                raise StopIteration
            self._read()
        return self._events.popleft()

    def close(self) -> None:
        self._ended = True
        self._events.clear()
        self._relay.close()

    def _read(self) -> None:
        """读上游的一行，把它换成的事件（多半没有或一个）放进 _events。"""
        try:
            line = next(self._relay).decode()
        except StopIteration:
            self._finished()
            return
        except httpx2.HTTPError as exc:  # 内层已经照出错收尾了
            self._failed(f"The upstream model provider closed the stream ({type(exc).__name__}).")
            return
        payload = line[5:].strip() if line.startswith("data:") else ""
        if not payload or payload == "[DONE]":
            return
        chunk = _sse_json(payload)
        error = chunk.get("error")
        if error:
            self._relay.fail()
            message = error.get("message") if isinstance(error, dict) else None
            self._failed(
                message if isinstance(message, str) else "The upstream model provider failed."
            )
            return
        for key in ("usage", "model"):
            if chunk.get(key):
                self._seen[key] = chunk[key]
        choices = chunk.get("choices")
        for choice in choices if isinstance(choices, list) else []:
            if isinstance(choice, dict) and (choice.get("index") or 0) == 0:
                finish = choice.get("finish_reason")
                self._finish = finish if isinstance(finish, str) else self._finish
        text = _delta_text(chunk)
        if text:
            self._pieces.append(text)
            self._events.append(self._at("response.output_text.delta", delta=text, logprobs=[]))

    def _finished(self) -> None:
        self._ended = True
        text = "".join(self._pieces)
        final = self._response("completed", text)
        kind = "response.completed" if final["status"] == "completed" else "response.incomplete"
        self._events += [
            self._at("response.output_text.done", text=text, logprobs=[]),
            self._at("response.content_part.done", part={**self._part, "text": text}),
            self._event("response.output_item.done", output_index=0, item=final["output"][0]),
            self._event(kind, response=final),
        ]

    def _failed(self, message: str) -> None:
        self._ended = True
        failed = self._response("failed")
        failed["error"] = {"code": "server_error", "message": message}
        self._events.append(self._event("response.failed", response=failed))

    def _response(self, status: str, text: str | None = None) -> dict[str, Any]:
        """这一刻的响应对象。text 为 None：还没有回答的样子（进行中、出错），output 是空的；
        否则是读完之后的（status 由 finish_reason 定，见 _chat_to_response）。"""
        choice = {"message": {"content": text or ""}, "finish_reason": self._finish}
        out = _chat_to_response(self._body, {**self._seen, "choices": [choice]}, "")
        out["id"] = self._id
        if text is None:
            out.update(status=status, output=[], completed_at=None, incomplete_details=None)
        else:
            out["output"][0]["id"] = self._item_id
        if text is None or "usage" not in self._seen:
            out["usage"] = None
        return out

    def _at(self, kind: str, **fields: Any) -> bytes:
        """这条消息的这段文字上的事件。"""
        return self._event(kind, item_id=self._item_id, output_index=0, content_index=0, **fields)

    def _event(self, kind: str, **fields: Any) -> bytes:
        payload = {"type": kind, "sequence_number": self._sequence, **fields}
        self._sequence += 1
        try:
            data = json.dumps(payload, ensure_ascii=False).encode()
        except UnicodeEncodeError:
            # 落单的代理项（请求里原样带回的字段，或者上游把一个字符的两半分在两块里）写不成
            # UTF-8：这个事件改用 \uXXXX 转义，JSON 的内容不变
            data = json.dumps(payload).encode()
        return b"event: " + kind.encode() + b"\ndata: " + data + b"\n\n"


class _RelayResponse(StreamingResponse):
    """流式响应一结束（读完、出错、客户端断开）就关掉 _Relay。

    Starlette 在客户端断开时不关同步迭代器，收尾要等垃圾回收：期间占着上游的连接，写回落在
    任意线程上、排在下一轮之后，在同一线程上还会等自己持有的会话锁，死锁。"""

    def __init__(self, chunks: Iterator[bytes], **kwargs: Any) -> None:
        super().__init__(chunks, **kwargs)
        self._chunks = chunks

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            close = getattr(self._chunks, "close", None)
            if close is not None:  # 写回要访问数据库与嵌入：放到工作线程，取消时也做完
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(close)


def _adapt(upstream: dict[str, Any], spec: ModelSpec, *, override: bool = False) -> None:
    """按模型目录补上供应商特有的参数（例如关掉思考模式），并处理推理模型的参数差异。调用方给了
    同名参数时用调用方的；override（令牌限定了 models）时用目录的：限定模型就是限定花费，调用方
    不能借 enable_thinking 之类的开关把便宜的模型变贵。"""
    for key, value in spec.extra_body.items():
        if override:
            upstream[key] = value
        else:
            upstream.setdefault(key, value)
    if spec.fixed_temperature:
        upstream.pop("temperature", None)
        upstream.pop("top_p", None)
    if spec.max_tokens_param == "max_completion_tokens" and "max_tokens" in upstream:
        upstream.setdefault("max_completion_tokens", upstream.pop("max_tokens"))


def _cap_output(upstream: dict[str, Any], spec: ModelSpec, cap: int) -> None:
    """令牌的 max_output_tokens：max_tokens 与 max_completion_tokens 不超过它（不是整数的也换成
    它），并且总按这个模型的写法（max_tokens_param）写上一份：没给的时候是 cap，只给了另一个名字
    时取给了的（已经压过的）值。以前只给 max_completion_tokens 时目录里写 max_tokens 的模型
    （DeepSeek、Qwen）收不到 max_tokens，供应商不认这个名字时上限就不起作用（第五轮体检）。"""
    given = [key for key in ("max_tokens", "max_completion_tokens") if key in upstream]
    for key in given:
        value = upstream[key]
        if not isinstance(value, int) or isinstance(value, bool) or value > cap:
            upstream[key] = cap
    if spec.max_tokens_param not in upstream:
        upstream[spec.max_tokens_param] = min((upstream[key] for key in given), default=cap)


def _rough_tokens(value: Any) -> int:
    """value（转发的请求体，或回答的文字）里的文字大约多少个 token：不是 ASCII 的字符一个算一个
    （汉字大约如此），别的三个字符一个；data URL（图片本身）不按长度，算 IMAGE_TOKENS 个。只给
    每日预算用（调用方停下、上游没来得及报用量的流），不进成本。"""
    if isinstance(value, str):
        if value.startswith("data:"):
            return IMAGE_TOKENS
        wide = sum(1 for ch in value if ch > "\x7f")
        return wide + (len(value) - wide + 2) // 3
    if isinstance(value, Mapping):
        return sum(_rough_tokens(item) for item in value.values())
    if isinstance(value, list | tuple):
        return sum(_rough_tokens(item) for item in value)
    return 0


def _well_formed(text: str) -> str:
    """写得成 UTF-8 的文字：分在两块里的一对代理项（"\\ud83d" + "\\ude00"）合成原来的那个字，
    真正落单的半个换成 U+FFFD；其余原样。"""
    if text.isascii():
        return text
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


class _JSON(JSONResponse):
    """JSONResponse，响应体里有落单的代理项（上游的回答截在半个字符上、请求里原样带回的字段）
    时改用 \\uXXXX 转义（与 _ResponsesRelay._event 相同，JSON 的内容不变）：以前写不成 UTF-8，
    调用方收到 500，而这次调用已经记了账。写得成 UTF-8 的响应体与 JSONResponse 逐字节相同。"""

    def render(self, content: Any) -> bytes:
        try:
            return super().render(content)
        except UnicodeEncodeError:
            return json.dumps(content, allow_nan=False, separators=(",", ":")).encode()


def _storable(message: dict[str, Any]) -> dict[str, Any]:
    """写回记忆的用户消息：图片只存请求里自带的 data URL，其余原样。

    网络图片不下载；本地路径与 file:// 一律不收——它们指向的是代理所在机器上的文件，
    远程调用方不能借此把服务器上的文件写进自己的记忆。"""
    content = message.get("content")
    if not isinstance(content, list):
        return message
    kept = [
        block
        for block in content
        # 不是对象的块不存（转发时原样在，由上游判断）：留着的话这一次写回每次都写不进去
        if isinstance(block, dict)
        and (block.get("type") != "image_url" or _image_url(block).startswith("data:"))
    ]
    return {**message, "content": kept}


def _last_user(messages: list[Any]) -> tuple[int, bool]:
    """最后一句用户消息的位置（没有时 -1），与这次请求是不是这一轮的后续请求。

    它之后只有系统消息（system、developer：有的聊天前端与框架每轮在末尾加一条提醒）或者什么都
    没有时是新的一轮：写回这句用户消息，上一轮留着的证据块不再用，请求里没有之前的消息时开新的
    会话。之后有别的消息（助手的工具调用、工具的结果、续写用的助手前缀，以及不认识的角色）时是
    后续请求：只写回回答。第十轮体检 Q4：以前凡是不以用户消息结尾的都算后续请求，每轮在末尾加
    提醒的调用方说的话从来不写进记忆、几段对话并成一个会话。没有用户消息时也算后续请求。"""
    anchor = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"), -1
    )
    if anchor < 0:
        return -1, True
    return anchor, any(m.get("role") not in ("system", "developer") for m in messages[anchor + 1 :])


def _digest(message: dict[str, Any]) -> str:
    """用户消息写回时的样子的 SHA-256（见 Kept）：与 _in_context 比对时的写法相同。"""
    return hashlib.sha256(
        stored_text(_storable(message)).strip().encode("utf-8", "surrogatepass")
    ).hexdigest()


def _image_url(block: dict[str, Any]) -> str:
    value = block.get("image_url")
    return str(value.get("url", "") if isinstance(value, dict) else value or "")


def _sse_json(payload: str) -> dict[str, Any]:
    try:
        chunk = json.loads(payload)
    except json.JSONDecodeError:
        return {}
    return chunk if isinstance(chunk, dict) else {}


def _answer_text(content: Any) -> str:
    """回答的 content → 写进记忆的文字。字符串原样；有的上游给的是内容块的列表
    （[{type: thinking}, {type: text}]）：只取 text 块的文字，直接连起来（流式的每一块是一小段，
    不能加空格），思考、推理的块不写；别的（None、不认识的形状）是空的。上游的响应不可信：
    块不是对象、text 不是字符串的跳过。以前列表原样交给写回：非流式 AttributeError（上游已经
    回答了 200，调用方却拿到 500），流式在收尾时 TypeError，用户的话也没写（第九轮体检 P5）。"""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(
        part["text"]
        for part in content
        if isinstance(part, dict)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
    )


def _first_choice(data: Mapping[str, Any]) -> dict[str, Any]:
    """非流式响应里的第一个回答（choices[0]）；上游的响应形状不对时是空的。"""
    choices = data.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    return choice if isinstance(choice, dict) else {}


def _first_message(data: Mapping[str, Any]) -> dict[str, Any]:
    """第一个回答的 message；形状不对时是空的。"""
    message = _first_choice(data).get("message")
    return message if isinstance(message, dict) else {}


def _delta_text(chunk: dict[str, Any]) -> str:
    """流式的一块里第一个回答（index 为 0，没写的算 0）新增的文字。n > 1 时每一块只带一个回答、
    各有各的 index：以前不看 index 取 choices[0]，几个回答的片段交错着拼成一句写进了记忆
    （"Berlin" 与 "Paris" 成了 "BerParlinis"），非流式却只写第一个（第九轮体检 P5）。"""
    choices = chunk.get("choices")
    for choice in choices if isinstance(choices, list) else []:
        if isinstance(choice, dict) and (choice.get("index") or 0) == 0:
            delta = choice.get("delta")
            return _answer_text(delta.get("content")) if isinstance(delta, dict) else ""
    return ""


def _count(value: Any) -> int:
    """用量里的一个数：不是非负整数的（缺了、字符串、布尔）算 0。"""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _usage(data: Mapping[str, Any]) -> Usage | None:
    """响应体（或流里的一块）里的 usage → Usage；没有、不是对象时 None。前缀缓存命中的 token：
    OpenAI、通义写在 prompt_tokens_details.cached_tokens，DeepSeek 写 prompt_cache_hit_tokens。"""
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return None
    prompt_details = usage.get("prompt_tokens_details")
    cached = prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None
    if cached is None:
        cached = usage.get("prompt_cache_hit_tokens")
    details = usage.get("completion_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    return Usage(
        input_tokens=_count(usage.get("prompt_tokens")),
        output_tokens=_count(usage.get("completion_tokens")),
        cached_input_tokens=_count(cached),
        reasoning_tokens=_count(reasoning),
    )


def _json(response: httpx2.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        return {"error": {"message": response.text[:500], "type": "upstream_error"}}
    return data if isinstance(data, dict) else {"data": data}


def _unreachable(exc: httpx2.TransportError) -> tuple[int, dict[str, Any]]:
    """上游连不上或超时：OpenAI 格式的 502 / 504（以前是没有说明的 500）。"""
    if isinstance(exc, httpx2.TimeoutException):
        message = f"The upstream model provider did not respond in time ({type(exc).__name__})."
        return 504, {"error": {"message": message, "type": "timeout", "code": "upstream_timeout"}}
    message = f"Could not reach the upstream model provider ({type(exc).__name__}: {exc})."
    return 502, {"error": {"message": message, "type": "upstream_error", "code": "upstream_error"}}


def _retry_headers(response: httpx2.Response) -> dict[str, str]:
    """上游出错时转给调用方的重试提示：OpenAI SDK 照 retry-after(-ms) 等待、照 x-should-retry
    决定重不重试。以前只转发了响应体，限流时调用方不知道该等多久。"""
    names = ("retry-after", "retry-after-ms", "x-should-retry")
    return {name: response.headers[name] for name in names if name in response.headers}


# ---------- /v1/embeddings ----------

# 向量接口出错（api/failures.py 的分类）→ OpenAI 格式里的 type（与对话转发的 _unreachable 相同）
_ERROR_TYPES = {"rate_limited": "rate_limit_error", "timeout": "timeout"}


def _embedding_input(raw: Any) -> list[str]:
    """input：一段文字或文字的列表。token ID 的数组不收（向量模型的分词这里不知道）。"""
    texts = [raw] if isinstance(raw, str) else raw
    if not isinstance(texts, list) or not texts:
        raise ProxyError(
            400, "input must be a string or a non-empty list of strings.", param="input"
        )
    if not all(isinstance(text, str) for text in texts):
        raise ProxyError(400, "input must be text: token arrays are not supported.", param="input")
    if not all(texts):
        raise ProxyError(400, "input must not contain empty strings.", param="input")
    if len(texts) > MAX_EMBED_INPUTS:
        raise ProxyError(400, f"input can have at most {MAX_EMBED_INPUTS} items.", param="input")
    return texts


def _vector(row: Any, encoding: str) -> list[float] | str:
    """一行向量 → float 列表，或 base64 编码的小端 float32（官方 OpenAI SDK 缺省请求 base64）。"""
    vector = np.asarray(row, dtype="<f4")
    if encoding == "base64":
        return base64.b64encode(vector.tobytes()).decode()
    return list(vector.tolist())


# ---------- /v1/responses ----------

# 照着转换的参数（text、reasoning 只收一部分，见 _text_options、_reasoning_options），与不影响
# 回答、照单全收的参数（store：这里不保存回答，响应里写 store: false；prompt_cache_retention 与
# prompt_cache_key 一样只是给供应商的缓存提示）
_RESPONSES_MAPPED = frozenset(
    {"model", "input", "instructions", "max_output_tokens", "temperature", "top_p", "user"}
    | {"text", "reasoning"}
)
_RESPONSES_IGNORED = frozenset(
    {"metadata", "store", "parallel_tool_calls", "service_tier", "prompt_cache_key"}
    | {"safety_identifier", "prompt_cache_retention"}
)
# 写成这些值时等于没给的参数；别的值（工具等）不支持。stream 为 true 时路由走 respond_stream，
# 不到这里。truncation 的 auto：代理不截断，放不下时是上游的 400，响应里照实写 disabled
_RESPONSES_DEFAULTS: dict[str, tuple[Any, ...]] = {
    "stream": (False,),
    "background": (False,),
    "tools": ([],),
    "tool_choice": ("auto", "none"),
    "include": ([],),
    "truncation": ("disabled", "auto"),
}


def _unsupported(what: str) -> ProxyError:
    """501：OpenAI 的 SDK 遇到 5xx 会重试，x-should-retry: false 让它不重试。"""
    return ProxyError(
        501,
        "The CueMem proxy supports a subset of the Responses API (text and image input, "
        f"text output, no tools, no stored responses). Not supported: {what}. "
        "Use /v1/chat/completions for the rest.",
        code="not_implemented",
        headers={"x-should-retry": "false"},
    )


def _responses_to_chat(body: Mapping[str, Any]) -> dict[str, Any]:
    """Responses 的请求 → Chat Completions 的请求：instructions 是第一条系统消息，input 的每条
    消息照抄（developer 写成 system；内容块收 input_text / output_text，拼成一段文字，用户消息
    里另收 input_image，见 _input_message）。text.format、text.verbosity 与 reasoning.effort
    换成 Chat Completions 的 response_format、verbosity 与 reasoning_effort，上游不认识时是
    它自己的出错（与 /v1/chat/completions 原样转发这些参数时相同）。"""
    unsupported = sorted(
        key
        for key, value in body.items()
        if value is not None
        and key not in _RESPONSES_MAPPED | _RESPONSES_IGNORED
        and value not in _RESPONSES_DEFAULTS.get(key, ())
    )
    if unsupported:
        raise _unsupported(", ".join(unsupported))
    instructions = body.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise ProxyError(400, "instructions must be a string.", param="instructions")
    raw = body.get("input")
    items = [{"role": "user", "content": raw}] if isinstance(raw, str) else raw
    if not isinstance(items, list) or not items:
        raise ProxyError(
            400, "input must be a string or a non-empty list of messages.", param="input"
        )
    messages = [{"role": "system", "content": instructions}] if instructions else []
    messages += [_input_message(item) for item in items]
    chat = {
        "model": body.get("model"),
        "messages": messages,
        "max_tokens": body.get("max_output_tokens"),
        "temperature": body.get("temperature"),
        "top_p": body.get("top_p"),
        "user": body.get("user"),  # 与 Chat Completions 一样：记忆属于哪个用户
        **_reasoning_options(body.get("reasoning")),
        **_text_options(body.get("text")),
    }
    return {key: value for key, value in chat.items() if value is not None}


def _reasoning_options(reasoning: Any) -> dict[str, Any]:
    """reasoning：只收 effort（→ reasoning_effort）；summary 等要的是推理的摘要，这里给不了。"""
    if reasoning is None:
        return {}
    if not isinstance(reasoning, dict):
        raise ProxyError(400, "reasoning must be an object.", param="reasoning")
    given = {key: value for key, value in reasoning.items() if value is not None}
    other = sorted(key for key in given if key != "effort")
    if other:
        raise _unsupported(", ".join(f"reasoning.{key}" for key in other))
    if "effort" in given and not isinstance(given["effort"], str):
        raise ProxyError(400, "reasoning.effort must be a string.", param="reasoning")
    return {"reasoning_effort": given["effort"]} if given else {}


def _text_options(text: Any) -> dict[str, Any]:
    """text：verbosity 照抄；format 的 json_object 与 json_schema（Responses 里是平铺的
    name / schema / strict / description）换成 Chat Completions 的 response_format，text 等于
    没给；别的类型与别的键 501。"""
    if text is None:
        return {}
    if not isinstance(text, dict):
        raise ProxyError(400, "text must be an object.", param="text")
    given = {key: value for key, value in text.items() if value is not None}
    other = sorted(key for key in given if key not in ("format", "verbosity"))
    if other:
        raise _unsupported(", ".join(f"text.{key}" for key in other))
    out: dict[str, Any] = {}
    if "verbosity" in given:
        if not isinstance(given["verbosity"], str):
            raise ProxyError(400, "text.verbosity must be a string.", param="text")
        out["verbosity"] = given["verbosity"]
    if "format" not in given:
        return out
    fmt = given["format"]
    if not isinstance(fmt, dict):
        raise ProxyError(400, "text.format must be an object.", param="text")
    kind = fmt.get("type")
    allowed = _TEXT_FORMATS.get(kind) if isinstance(kind, str) else None
    if allowed is None:
        raise _unsupported(f"text.format of type {kind!r}")
    fields = {key: value for key, value in fmt.items() if key != "type" and value is not None}
    other = sorted(key for key in fields if key not in allowed)
    if other:
        raise _unsupported(", ".join(f"text.format.{key}" for key in other))
    if kind == "json_object":
        out["response_format"] = {"type": "json_object"}
    elif kind == "json_schema":
        out["response_format"] = {"type": "json_schema", "json_schema": fields}
    return out


# text.format 的类型 → 除 type 以外收的键
_TEXT_FORMATS: dict[str, tuple[str, ...]] = {
    "text": (),
    "json_object": (),
    "json_schema": ("name", "schema", "strict", "description"),
}


def _input_message(item: Any) -> dict[str, Any]:
    """input 里的一条消息 → Chat Completions 的消息。只有文字块的消息照旧是用换行连起来的一段
    文字（转发的请求与以前逐字节相同）；用户消息里有 input_image（image_url 是字符串：data URL
    或网址）时 content 是内容块的列表，图片写成 image_url 块：与 /v1/chat/completions 的图片
    一样转发、写回时只存 data URL（_storable）。file_id 的图片存在 OpenAI 那边，这里取不到。"""
    if not isinstance(item, dict):
        raise ProxyError(400, "Each input item must be an object.", param="input")
    kind = item.get("type", "message")
    if kind != "message":
        raise _unsupported(f"input items of type {kind!r}")
    role = item.get("role")
    if role not in ("user", "assistant", "system", "developer"):
        raise ProxyError(400, f"Unknown message role {role!r}.", param="input")
    content = item.get("content")
    if isinstance(content, list):
        blocks: list[dict[str, Any]] = []
        for part in content:
            part_type = part.get("type") if isinstance(part, dict) else None
            if part_type == "input_image" and role == "user":
                blocks.append(_image_block(part))
            elif part_type in ("input_text", "output_text"):
                blocks.append({"type": "text", "text": str(part.get("text") or "")})
            elif part_type == "input_image":
                raise _unsupported(f"input_image content in {role} messages")
            else:
                raise _unsupported(
                    f"{part_type or 'non-text'} content (only input_text and input_image)"
                )
        if all(block["type"] == "text" for block in blocks):
            content = "\n".join(block["text"] for block in blocks)
        else:
            content = blocks
    elif not isinstance(content, str):
        raise ProxyError(400, "Message content must be a string or a list.", param="input")
    return {"role": "system" if role == "developer" else role, "content": content}


def _image_block(part: dict[str, Any]) -> dict[str, Any]:
    """Responses 的 input_image 块 → Chat Completions 的 image_url 块（detail 给了时照抄）。"""
    url = part.get("image_url")
    if part.get("file_id") is not None or not isinstance(url, str):
        raise _unsupported("input_image with file_id (send the image as a data URL or a URL)")
    image: dict[str, Any] = {"url": url}
    if part.get("detail") is not None:
        image["detail"] = part["detail"]
    return {"type": "image_url", "image_url": image}


def _text_echo(body: Mapping[str, Any]) -> dict[str, Any]:
    """响应里的 text：请求给的 format（没给时是 text）与 verbosity 照抄回去。"""
    text = body.get("text")
    given = text if isinstance(text, dict) else {}
    out: dict[str, Any] = {"format": given.get("format") or {"type": "text"}}
    if given.get("verbosity") is not None:
        out["verbosity"] = given["verbosity"]
    return out


def _chat_to_response(
    body: Mapping[str, Any], data: Mapping[str, Any], model: str
) -> dict[str, Any]:
    """Chat Completions 的回答 → Responses 的响应对象（一条 assistant 消息，一段 output_text）。
    回答被截断（length）或被内容审核拦下时 status 是 incomplete。"""
    choice = _first_choice(data)
    text = _answer_text(_first_message(data).get("content"))
    finish = choice.get("finish_reason")
    reason = {"length": "max_output_tokens", "content_filter": "content_filter"}.get(
        finish if isinstance(finish, str) else ""
    )
    status = "incomplete" if reason else "completed"
    usage = _usage(data) or Usage()
    reported = data.get("usage")
    total = _count(reported.get("total_tokens")) if isinstance(reported, dict) else 0
    now = int(time.time())
    return {
        "id": f"resp_{uuid.uuid4().hex}",
        "object": "response",
        "created_at": data.get("created") or now,
        "completed_at": now if status == "completed" else None,
        "status": status,
        "background": False,
        "error": None,
        "incomplete_details": {"reason": reason} if reason else None,
        "instructions": body.get("instructions"),
        "max_output_tokens": body.get("max_output_tokens"),
        "metadata": body.get("metadata") or {},
        "model": data.get("model") or model,
        "output": [
            {
                "type": "message",
                "id": f"msg_{uuid.uuid4().hex}",
                "status": status,
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": text, "annotations": [], "logprobs": []}
                ],
            }
        ],
        "parallel_tool_calls": body.get("parallel_tool_calls") is not False,
        "previous_response_id": None,
        "store": False,
        "temperature": body.get("temperature"),
        "text": _text_echo(body),
        "tool_choice": body.get("tool_choice") or "auto",
        "tools": [],
        "top_p": body.get("top_p"),
        "truncation": "disabled",
        "usage": {
            "input_tokens": usage.input_tokens,
            "input_tokens_details": {
                "cached_tokens": usage.cached_input_tokens,
                "cache_write_tokens": 0,
            },
            "output_tokens": usage.output_tokens,
            "output_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
            "total_tokens": total or usage.input_tokens + usage.output_tokens,
        },
        "user": body.get("user"),
    }


def _headers(turn: Turn, model: str) -> dict[str, str]:
    """响应头：控制器的决定（X-CueMem-Level / -Recalled / -Reasons / -Session）与实际转发给上游的
    模型 ID（X-CueMem-Model：请求的模型不认识、改用了默认模型时，调用方由此知道）。"""
    if turn.space is None:
        return {"X-CueMem-Level": "none", "X-CueMem-Model": model}
    out = {
        "X-CueMem-Level": turn.level,
        "X-CueMem-Recalled": str(turn.recalled),
        "X-CueMem-Reasons": "; ".join(turn.reasons),
        "X-CueMem-Model": model,
    }
    if turn.run is not None:
        out["X-CueMem-Session"] = turn.run.session_id
    if turn.abstained:
        out["X-CueMem-Abstained"] = "true"
    if turn.rollup_items > 0:
        out["X-CueMem-Rollup-Items"] = str(turn.rollup_items)
    if turn.high_res:
        out["X-CueMem-High-Res"] = "1"
    if turn.conflict_count > 0:
        out["X-CueMem-Conflicts"] = str(turn.conflict_count)
    # 响应头只能是 latin-1：理由里偶尔有别的字符
    return {k: v.encode("ascii", "replace").decode() for k, v in out.items()}


def proxy_router(proxy: MemoryProxy, *, dependencies: list[Any] | None = None) -> APIRouter:
    """/v1/models、/v1/chat/completions、/v1/responses 与 /v1/embeddings；可以挂在 cuemem serve 的
    应用上，也可以单独运行。dependencies 要有 api.auth.guard（认出令牌，按它的作用域检查用户）。"""
    router = APIRouter(dependencies=dependencies or [])

    @router.get("/v1/models")
    def models() -> dict[str, Any]:
        return proxy.models()

    @router.post("/v1/chat/completions")
    def completions(body: Annotated[dict[str, Any], Depends(_body)], request: Request) -> Response:
        headers = {k.lower(): v for k, v in request.headers.items()}
        who = principal_of(request)
        try:
            if body.get("stream"):
                status, chunks, extra = proxy.stream(body, headers, who)
                if status != 200:
                    return Response(b"".join(chunks), status, extra, media_type="application/json")
                return _RelayResponse(chunks, headers=extra, media_type="text/event-stream")
            status, data, extra = proxy.complete(body, headers, who)
        except ProxyError as exc:
            return exc.response()
        return _JSON(data, status, extra)

    @router.post("/v1/responses")
    def responses(body: Annotated[dict[str, Any], Depends(_body)], request: Request) -> Response:
        headers = {k.lower(): v for k, v in request.headers.items()}
        who = principal_of(request)
        try:
            if body.get("stream") is True:
                status, chunks, extra = proxy.respond_stream(body, headers, who)
                if status != 200:
                    return Response(b"".join(chunks), status, extra, media_type="application/json")
                return _RelayResponse(chunks, headers=extra, media_type="text/event-stream")
            status, data, extra = proxy.respond(body, headers, who)
        except ProxyError as exc:
            return exc.response()
        return _JSON(data, status, extra)

    @router.post("/v1/embeddings")
    def embeddings(body: Annotated[dict[str, Any], Depends(_body)]) -> Response:
        try:
            data, extra = proxy.embeddings(body)
        except ProxyError as exc:
            return exc.response()
        return _JSON(data, 200, extra)

    return router


async def _body(request: Request) -> dict[str, Any]:
    # 只收 JSON：text/plain、表单与不带 Content-Type 的 POST 是浏览器不经预检就能跨站发的请求
    media = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media != "application/json" and not (
        media.startswith("application/") and media.endswith("+json")
    ):
        raise HTTPException(415, "Content-Type must be application/json.")
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(400, "The request body must be JSON.") from exc
    if not isinstance(body, dict):
        raise HTTPException(400, "The request body must be a JSON object.")
    return body


def create_proxy_app(
    proxy: MemoryProxy,
    *,
    token: str | None = None,
    keys: AnyKeys | None = None,
    allowed_hosts: Sequence[str] | None = None,
    origin_hosts: Sequence[str] = (),
    allow_ip_hosts: bool = False,
    max_body_bytes: int = MAX_BODY_BYTES,
    metrics: bool = False,
) -> FastAPI:
    """单独运行的记忆代理（cuemem proxy）。token 非空时要求 Authorization: Bearer <token>：
    OpenAI SDK 的 api_key 填这个令牌即可（上游的 Key 由 CueMem 的配置提供）。keys：另有限定作用域
    的令牌（Keys.from_env；给了时不看 token），每个令牌只能用作用域里的用户。

    不接受别的网站发来的浏览器请求；allowed_hosts、origin_hosts、allow_ip_hosts 同
    api.app.create_app。
    max_body_bytes：请求体的上限（字节，超过时 413，见 api/limits.py），cuemem proxy 从环境变量
    CUEMEM_MAX_BODY_BYTES 读。
    metrics：提供 GET /metrics（Prometheus 文本格式，只给管理令牌；默认不提供，见
    api/metrics.py）。cuemem proxy --metrics 或 CUEMEM_METRICS=1。"""
    from cuemem.api import metrics as metrics_
    from cuemem.api.app import (
        SWEEP_INTERVAL_S,
        _adopt_after,
        _guard,
        _readiness,
        _sweep,
        _sweep_jobs,
    )

    stop = threading.Event()
    registry = metrics_.for_system(proxy.system) if metrics else None
    if registry is not None:
        proxy.on_throttle = registry.throttled

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # 每分钟把空闲的会话交给后台抽取；启动一个闲置期之后，把之前的进程（崩溃时）留下、没人
        # 接着写的会话交给抽取（一次）；设了 traces_retention_days、expired_retention_days 时再删
        # 过期的 trace、过期的记忆
        adopt = _adopt_after(proxy.system, proxy.idle_s)
        jobs = _sweep_jobs(proxy.system, proxy.close_idle, adopt)
        if registry is not None:  # 排在最后：数据库的锁被占着时不耽误前面的
            jobs.append(metrics_.refresh_stats(proxy.system, registry))
        threading.Thread(
            target=_sweep,
            args=(stop, SWEEP_INTERVAL_S, *jobs),
            name="cuemem-proxy-sweep",
            daemon=True,
        ).start()
        try:
            yield
        finally:  # 退出时把进行中的会话都登记抽取（后台没做完的，下次巩固时完成）
            stop.set()
            proxy.close_all()

    app = FastAPI(
        title="CueMem memory proxy",
        version=__version__,
        description="OpenAI-compatible chat completions with long-term memory.",
        lifespan=lifespan,
        docs_url=None,  # /docs 是 api/docs.py 的页面（固定版本、带完整性校验），没有 /redoc
        redoc_url=None,
        swagger_ui_oauth2_redirect_url=None,
    )
    add_docs(app)

    # 根路径以前是 404，而启动时写出的地址（…/v1）也是 404：打开它的人看不出服务在不在（第十轮
    # 体检 Q9）。不鉴权，同 /health
    @app.get("/", include_in_schema=False)
    async def index(request: Request) -> dict[str, Any]:
        root = str(request.scope.get("root_path", "")).rstrip("/")
        return {
            "name": "cuemem memory proxy",
            "version": __version__,
            "base_url": root + "/v1",
            "models": root + "/v1/models",
            "docs": root + "/docs",
            "health": root + "/health",
            "ready": root + "/ready",
        }

    @app.get("/health")  # async：不排在默认线程池后面（open_runs 只拿一下锁）
    async def health() -> dict[str, Any]:
        waiting, dropped = proxy.write_backs()
        return {
            "ok": True,
            "version": __version__,
            "open_runs": proxy.open_runs(),
            "write_backs_waiting": waiting,
            "write_backs_dropped": dropped,
        }

    ready_limiter = anyio.CapacityLimiter(2)

    @app.get("/ready")  # 向量库与后台抽取能不能用，同 serve 的 /api/ready
    async def ready() -> JSONResponse:
        return await _readiness(proxy.system, ready_limiter)

    keys = keys if keys is not None else Keys.from_token(token)
    app.include_router(proxy_router(proxy, dependencies=guard(keys)))
    if registry is not None:

        def live() -> dict[str, float]:  # /metrics 里当场从内存读的几项
            waiting, dropped = proxy.write_backs()
            return {
                "cuemem_open_runs": proxy.open_runs(),
                "cuemem_write_backs_waiting": waiting,
                "cuemem_write_backs_dropped_total": dropped,
                **metrics_.worker_alive(proxy.system),
            }

        metrics_.add_route(app, registry, keys, live)
    _guard(
        app,
        allowed_hosts,
        origin_hosts,
        max_body_bytes=max_body_bytes,
        keys=keys,
        allow_ip_hosts=allow_ip_hosts,
        on_throttle=registry.throttled if registry is not None else None,
    )
    if registry is not None:  # 最后装：在最外层
        metrics_.install(app, registry)
    return app
