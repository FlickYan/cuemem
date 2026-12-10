"""MemorySystem：把存储、向量化、写入、巩固、检索、回答组装在一起的门面。

上层（CLI、评测 runner、之后的 Agent 与 API 服务）只和它打交道。
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Literal

import httpx2
from pydantic import BaseModel, Field

from cuemem.config import Settings
from cuemem.core.models import (
    Answer,
    Conversation,
    CoreMemory,
    Entity,
    Fact,
    Hit,
    MediaItem,
    MemoryUnit,
    SessionIn,
    Turn,
    TurnMeta,
)
from cuemem.core.timeutil import expiry_instant, naive_local, valid_period
from cuemem.core.trace import (
    Trace,
    TraceSink,
    current_trace,
    note,
    record_event,
    span,
    start_trace,
    trace_queries,
    write_trace,
)
from cuemem.core.types import AskMode, RecallMode
from cuemem.embed import CachedEmbedder, build_embedder, build_image_embedder
from cuemem.embed.base import FloatArray, SparseVector, TextEmbedder
from cuemem.embed.multimodal import DashScopeMultimodalEmbedder, ImageEmbedder
from cuemem.errors import ConsolidationError
from cuemem.expiry import expired_ids, visible_core
from cuemem.llm.cache import ResponseCache
from cuemem.llm.client import LLMClient
from cuemem.llm.ledger import Ledger
from cuemem.read.agent import ToolReader
from cuemem.read.bandit import OnlineGateCalibrator
from cuemem.read.consistency import (
    SpaceAuditReport,
    apply_recency_decay,
    audit_space_health,
    deduplicate_hits,
    detect_fact_conflicts,
    mmr_rerank_hits,
)
from cuemem.read.controller import (
    DEFAULT_MODEL,
    HYBRID_BAND,
    HYBRID_CONFIDENCE,
    LearnedController,
    LLMRouter,
    RouteDecision,
    Router,
    RuleController,
)
from cuemem.read.facts import FactAugmentedRetriever, ImageMode, MemoryView, Validity
from cuemem.read.l1 import L1Candidates, L1Config, L1Result, L1Retriever
from cuemem.read.l2 import L2Config, L2Retriever
from cuemem.read.naive import NaiveRetriever
from cuemem.read.plan import QueryPlan, rule_plan
from cuemem.read.probe import Probe
from cuemem.read.query import analyze as analyze_query
from cuemem.read.reader import Reader
from cuemem.read.relations import EntityNeighborhood, explore_entity_relations
from cuemem.read.rerank import Reranker
from cuemem.read.rollup import RollupIndex
from cuemem.read.timeline import EntityTimeline, build_entity_timeline
from cuemem.store.files import (
    lock_database,
    opening,
    private_dirs,
    storage_dirs,
    unlock_database,
)
from cuemem.store.media import MediaStore
from cuemem.store.sqlite import MemoryDB
from cuemem.store.vector import VectorStore
from cuemem.write.consolidate import (
    MAX_ATTEMPTS,
    REBUILD_PENDING,
    ConsolidationReport,
    ConsolidationWorker,
    Consolidator,
    scope,
    unit_payload,
)
from cuemem.write.extract import PIPELINE_VERSION
from cuemem.write.online import IngestReport, OnlineWriter, media_payload
from cuemem.write.profile import StructuredProfile, build_structured_profile

logger = logging.getLogger(__name__)

Level = Literal["l0", "l1", "l2"]


@dataclass
class Recall:
    """一次检索（不回答）的结果：走了哪一档、交给回答模型的材料，以及过程记录。"""

    level: Level
    view: MemoryView
    decision: RouteDecision | None = None  # mode="auto" 时检索控制器的决定
    router: Router | None = None  # 实际用的控制器（没有模型文件时 learned 退回 rule）
    plan: QueryPlan | None = None  # L2 的检索计划（阅读提示用）
    details: dict[str, Any] = field(default_factory=dict)  # L2 的计划、充分性检查等
    # 学到的控制器的探针打过分的候选（mode="auto" 时）：L0 改走 L1 时直接打包（见 retrieve）
    candidates: L1Candidates | None = None
    # hide_expired 时算出的过期记忆（没打开时 None）：改走 L1 的第二次检索传回去，不再算一遍
    expired: frozenset[str] | None = None
    # 探针提取的 54 维特征（mode="auto" + learned 路由时填充，供在线 Bandit 校准使用）
    probe_features: dict[str, float] | None = None


@dataclass
class ForgetReport:
    space_id: str
    turns_deleted: int
    sessions_affected: list[str]
    facts_before: int
    facts_after: int
    embed_cache_purged: int
    llm_cache_purged: int
    elapsed_ms: float
    images_deleted: int = 0  # 删除的原图文件数（同一张图被别的发言引用时保留）
    cascaded: int = 0  # 沿引用扩散多删的发言数（后来的回复引用过被删的记忆）
    traces_removed: int = 0  # 删除的 trace 条数（属性里有被删的原话）
    restated: int = 0  # 原始日志里复述了被删信息（没有引用、追不到）而一起删的发言数（N10）
    regrown: int = 0  # 重建后仍在复述被删信息、因而跟着删掉出处的事实数（N10）
    # 删除做完之后重建派生记忆（或检查转述）时的出错，"类型: 原话"（只在 report_rebuild_errors
    # 时有，否则抛出）：没做完的巩固任务留着，下次巩固时补齐，在那之前事实可能不全
    rebuild_error: str | None = None

    def merged(self, later: ForgetReport) -> ForgetReport:
        """同一次遗忘的后续几轮并进来：计数相加，删除前后的事实数取首尾。"""
        return replace(
            self,
            turns_deleted=self.turns_deleted + later.turns_deleted,
            sessions_affected=sorted({*self.sessions_affected, *later.sessions_affected}),
            facts_after=later.facts_after,
            embed_cache_purged=self.embed_cache_purged + later.embed_cache_purged,
            llm_cache_purged=self.llm_cache_purged + later.llm_cache_purged,
            elapsed_ms=self.elapsed_ms + later.elapsed_ms,
            images_deleted=self.images_deleted + later.images_deleted,
            cascaded=self.cascaded + later.cascaded,
            traces_removed=self.traces_removed + later.traces_removed,
            restated=self.restated + later.restated,
            regrown=self.regrown + later.regrown,
            rebuild_error=later.rebuild_error or self.rebuild_error,
        )


REGROWN_SYSTEM = (
    "You check whether information the user asked to forget is still in their memory. "
    "You get one deleted fact and a numbered list of facts that remain. List the remaining "
    "facts that still reveal the deleted information, fully or in part: a restatement, the same "
    "detail in other words, or a vaguer version that still gives it away. A fact that only "
    "mentions the same person or topic, or says something different about it, does not count. "
    'Reply with JSON only: {"same": [numbers]}'
)


RESTATED_SYSTEM = (
    "You check whether information the user asked to forget is still in their conversation "
    "history. You get one deleted fact and numbered messages from the remaining conversation. "
    "List the messages that still reveal the deleted information, fully or in part: for example "
    "the assistant restating it in passing, or the same detail in other words. A message that "
    "only mentions the same person or topic, or says something different about it, does not "
    'count. Reply with JSON only: {"same": [numbers]}'
)


REGROW_ROUNDS = 3  # 遗忘后追查复述的轮数上限（每轮要重建一次派生记忆）


class RegrownOutput(BaseModel):
    same: list[int] = Field(default_factory=list)


def controller_path(name: str) -> Path:
    """检索控制器模型文件（retrieval.controller）的位置：相对路径相对 src/cuemem/read/。"""
    path = Path(name)
    return path if path.is_absolute() else DEFAULT_MODEL.parent / path


def load_controller(settings: Settings) -> LearnedController | None:
    """按配置（retrieval.controller）加载检索控制器的模型文件；没有时返回 None（退回规则版）。"""
    path = controller_path(settings.retrieval.controller)
    return LearnedController.load(path) if path.exists() else None


def image_mode(cfg: L1Config) -> ImageMode:
    """检索用哪种图片描述，回答时就展示哪种（不用描述时只留 [Image] 占位）。"""
    if cfg.image_kind == "image":
        return "context"
    if cfg.image_kind == "image_iso":
        return "isolated"
    return "none"


def route_details(recall: Recall) -> dict[str, Any]:
    """控制器的决定，记在回答的 details["route"] 里（评测结果与 Agent 的轨迹面板都用）。"""
    decision = recall.decision
    assert decision is not None
    return {
        "router": recall.router,
        "level": decision.level,
        "see": decision.see,
        "reasons": decision.reasons,
        **({"scores": decision.scores} if decision.scores else {}),
    }


def build_reranker(
    settings: Settings,
    *,
    llm: LLMClient,
    ledger: Ledger | None,
    http_client: httpx2.Client | None = None,
) -> Reranker | None:
    """重排模型（L2 用）。没有对应供应商的 Key 时返回 None，L2 不做重排。"""
    name = settings.rerank.provider
    provider = settings.providers.get(name) if name is not None else None
    api_key = provider.api_key() if provider is not None else None
    if api_key is None:
        return None
    return Reranker(
        settings.rerank, api_key, http_client=http_client, cache=llm.cache, ledger=ledger
    )


def _strings(value: Any) -> Iterator[str]:
    """JSON 结构里的全部字符串（trace 的 spans、events 里按 ID 记着检索到的记忆）。"""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:300]}"


def _record_profile(core: CoreMemory | None) -> None:
    """往当前 trace 记下交给模型的画像出自哪些事实（profile 事件）：回答常常只是转述画像里的
    一行，trace 里没有原话也没有 ID，遗忘这条事实时就找不到它（第七轮体检 P4）。有了 ID，
    _remove_traces 按 ID 删掉这些 trace。画像几乎每次都给，遗忘画像里的事实会删掉这个空间
    几乎所有问答的 trace（宁可多删，同 D-046、D-051）。不在 trace 里时什么也不做。"""
    if core is not None and core.fact_ids:
        record_event("profile", facts=list(core.fact_ids))


def _without_images(text: str) -> str:
    """发言原文去掉图片标记、合并空白：记忆代理拿用户消息的文字部分（evidence.message_text）
    做检索查询，写进日志的却是带 "<image>" 标记的原话（evidence.stored_text）。"""
    return " ".join(text.replace("<image>", " ").split())


def _text_only(questions: Sequence[str]) -> list[str]:
    """要删查询向量的提问，带图的另外加上去掉图片标记的文字（见 _without_images）。"""
    return [*questions, *(_without_images(q) for q in questions if "<image>" in q)]


def _space_needle(space_id: str) -> str:
    """trace 的一行属于这个空间时必定含有的文字（TraceSink.remove 的 contains）：属性里的
    "space": "<空间 ID>"。要与 TraceSink.write 的 json.dumps(…, ensure_ascii=False) 写法
    一致（默认的分隔符 ": "），否则会漏删。"""
    return '"space": ' + json.dumps(space_id, ensure_ascii=False)


class _ReadGate:
    """一个空间的读写门（见 MemorySystem.reading）：读取可以同时进行，遗忘独占。遗忘先等进行中的
    读取做完，等着的时候新来的读取排在它后面（不会一直等不到）。同一线程里读可以重入（ask 里的
    检索、Agent 一轮对话里的检索），遗忘里的读取直接通过，删除空间里的遗忘可以重入。

    持有读的线程不能再拿独占（遗忘、删除空间与巩固在 MemorySystem 里先查 reading_here、报错）：
    独占在巩固锁之后拿（锁的顺序见 MemorySystem.reading），读取里遗忘会与另一个拿着巩固锁、
    等这个读取做完的遗忘互相等死。"""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers = 0  # 持有读的线程数
        self._writer: int | None = None  # 持有写的线程
        self._writes = 0  # 写的重入深度
        self._waiting = 0  # 等着写的线程数
        self._local = threading.local()  # 本线程读的重入深度

    @contextmanager
    def shared(self) -> Iterator[None]:
        if self._writer == threading.get_ident():  # 遗忘自己要读：已经独占了
            yield
            return
        depth = getattr(self._local, "depth", 0)
        if depth == 0:
            with self._cond:
                while self._writer is not None or self._waiting:
                    self._cond.wait()
                self._readers += 1
        self._local.depth = depth + 1
        try:
            yield
        finally:
            self._local.depth = depth
            if depth == 0:
                with self._cond:
                    self._readers -= 1
                    self._cond.notify_all()

    @contextmanager
    def shared_now(self) -> Iterator[bool]:
        """不等的 shared：别的线程正独占或等着独占（遗忘、删除空间进行中）时给 False，没拿到读；
        否则与 shared 相同，给 True。"""
        mine = self._writer == threading.get_ident() or getattr(self._local, "depth", 0) > 0
        if not mine:
            with self._cond:
                if self._writer is not None or self._waiting:
                    free = False
                else:
                    # 先占一个读：下面的 shared 重入时不用再等，期间遗忘进不来
                    self._readers += 1
                    free = True
            if not free:
                yield False
                return
            self._local.depth = 1
        try:
            with self.shared():  # 重入（或遗忘自己的读）
                yield True
        finally:
            if not mine:
                self._local.depth = 0
                with self._cond:
                    self._readers -= 1
                    self._cond.notify_all()

    def reading_here(self) -> bool:
        """本线程持有读（不算遗忘自己的读：那时它已经独占了）。"""
        return self._writer != threading.get_ident() and getattr(self._local, "depth", 0) > 0

    def held(self) -> bool:
        """本线程持有读或独占：这期间这个空间不会被遗忘。"""
        return self._writer == threading.get_ident() or getattr(self._local, "depth", 0) > 0

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        me = threading.get_ident()
        with self._cond:
            if self._writer == me:
                self._writes += 1
            else:
                self._waiting += 1
                try:
                    while self._writer is not None or self._readers:
                        self._cond.wait()
                finally:
                    self._waiting -= 1
                self._writer, self._writes = me, 1
        try:
            yield
        finally:
            with self._cond:
                self._writes -= 1
                if self._writes == 0:
                    self._writer = None
                    self._cond.notify_all()


_OPEN_MARKS = "open-session:"  # 进行中的会话的标记的共同前缀（见 _open_mark）


def _open_mark(space_id: str, session_id: str = "") -> str:
    """进行中的会话在数据库里的标记（元信息的键）；session_id 为空时是这个空间全部标记的
    共同前缀。空间 ID 带上长度：一个空间的前缀不会同时是另一个空间的前缀。"""
    return f"{_OPEN_MARKS}{len(space_id)}:{space_id}:{session_id}"


def _parse_open_mark(key: str) -> tuple[str, str] | None:
    """_open_mark 的反过来：（空间，会话）；不是这个格式时 None。"""
    size, _, rest = key.removeprefix(_OPEN_MARKS).partition(":")
    if not size.isdigit() or len(rest) <= int(size) or rest[int(size)] != ":":
        return None
    return rest[: int(size)], rest[int(size) + 1 :]


REINDEX_BATCH = 256  # reindex 每批向量化、写入几个单元（只影响内存，缓存按单条文本命中）
HANDED_OVER_KEPT = 10_000  # 记着本进程接手过的多少个会话（见 adopt_open、resume_left_open）


def vector_gaps(
    db: MemoryDB, vectors: VectorStore, space_id: str, *, images: bool
) -> dict[str, tuple[int, int]]:
    """这个空间的数据库与向量库对不上的地方：种类 → （数据库里几个，向量库里几个），只列对不上
    的。图片记作 "media"（images=False，没开图片向量时不比）；向量库里有、数据库里没有这一种的
    点记作 "other"。只比个数（cuemem doctor --vectors），补齐用 MemorySystem.reindex。"""
    gaps: dict[str, tuple[int, int]] = {}
    counted = 0
    for kind, expected in db.unit_counts(space_id).items():
        got = vectors.count(space_id, kinds=[kind])
        counted += got
        if got != expected:
            gaps[kind] = (expected, got)
    rest = vectors.count(space_id) - counted
    if rest:
        gaps["other"] = (0, rest)
    if images:
        expected, got = len(db.get_media(space_id)), len(vectors.media_ids(space_id))
        if got != expected:
            gaps["media"] = (expected, got)
    return gaps


def import_batches(
    pieces: Iterable[tuple[SessionIn, int]], max_turns: int = 256
) -> list[list[tuple[SessionIn, int]]]:
    """把要写入的几段（会话，第一句的序号）按顺序合成几批：一批里的发言加起来不超过 max_turns，
    一段不拆开（比上限还长的一段自己一批）。OnlineWriter 每批向量化一次、写一次向量库。

    第九轮体检：以前每段一批，导入 50 个各一句的会话就是 50 个向量请求（默认每个请求能带 10 段
    文本），迁移几千条记忆时是几千个串行的请求。上限让一次写向量库的点数有界：全部合成一批时，
    5,000 条记忆在 Qdrant 服务端是一个几十 MB 的请求。"""
    batches: list[list[tuple[SessionIn, int]]] = []
    size = 0
    for piece in pieces:
        turns = len(piece[0].turns)
        if not batches or size + turns > max_turns:
            batches.append([])
            size = 0
        batches[-1].append(piece)
        size += turns
    return batches


class MemorySystem:
    def __init__(
        self,
        settings: Settings,
        *,
        db: MemoryDB,
        vectors: VectorStore,
        embedder: TextEmbedder,
        llm: LLMClient,
        ledger: Ledger,
        tracer: TraceSink | None = None,
        owns_ledger: bool = True,
        owns_caches: bool = False,
        split_truncated: bool = False,
        reranker: Reranker | None = None,
        media: MediaStore | None = None,
        image_embedder: ImageEmbedder | None = None,
        db_lock: IO[str] | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self._db_lock = db_lock  # from_settings 给数据库加的锁（见 lock_database），close 时放掉
        self.vectors = vectors
        vectors.owned_units = db.some_unit_ids  # 旧名字的集合按数据库核对归属（见 collection_name）
        self.embedder = embedder
        self.llm = llm
        self.ledger = ledger
        self.tracer = tracer
        self._owns_ledger = owns_ledger  # 评测时账本由多个线程共享，不能由单个系统关闭
        # LLM 缓存与向量缓存只在自己建的时候（from_settings）随系统关闭：评测时多个系统共用
        self._owns_caches = owns_caches
        self.media = media
        self.image_embedder = image_embedder
        self.writer = OnlineWriter(
            db, vectors, embedder, media=media, image_embedder=image_embedder
        )
        self.consolidator = Consolidator(
            db,
            vectors,
            embedder,
            llm,
            settings.consolidation,
            open_sessions=self._held,
            holding_open=self._holding_held,
            # 抽取的回复被截断时把窗口分小再抽（Extractor）。只有 from_settings 打开：评测直接
            # 构造 MemorySystem，请求照旧
            split_truncated=split_truncated,
        )
        self.retriever = NaiveRetriever(db, vectors, embedder)
        self.fact_retriever = FactAugmentedRetriever(db, vectors, embedder)
        self.l1 = L1Retriever(db, vectors, embedder, image_embedder=image_embedder)
        self.l2 = L2Retriever(db, vectors, embedder, llm, self.l1, reranker=reranker)
        # 聚合账本倒排索引按 space_id LRU 缓存（v0.15），以 db.derived_version O(1) 校验失效
        self._rollup_cache: OrderedDict[str, tuple[tuple[int, ...], RollupIndex]] = OrderedDict()
        self.probe = Probe(db, self.l1)
        self.controller = RuleController()
        # 检索控制器（N7 / N11）：模型文件由 scripts/n7_controller.py（v1）、
        # scripts/n11_controller_v2.py（v2，默认）训练导出；没有时退回规则版
        self.learned = load_controller(settings)
        self.calibrator: OnlineGateCalibrator | None = None
        self._bandit_path: Path | None = None
        if settings.retrieval.online_calibration and self.learned is not None:
            n_feat = len(self.learned.model.features)
            raw_path = settings.retrieval.bandit_state_path
            if raw_path:
                self._bandit_path = Path(raw_path)
            if self._bandit_path is not None and self._bandit_path.is_file():
                try:
                    loaded_cal = OnlineGateCalibrator.load(self._bandit_path)
                    if loaded_cal.n_features == n_feat:
                        self.calibrator = loaded_cal
                except (OSError, ValueError, KeyError) as exc:
                    logger.warning(
                        "Failed to load bandit state from %s: %s", self._bandit_path, exc
                    )
            if self.calibrator is None:
                self.calibrator = OnlineGateCalibrator(n_feat)
            self.learned.calibrator = self.calibrator
        self.router = LLMRouter(llm)
        self.reader = Reader(llm)
        self.agent = ToolReader(llm)
        self.worker: ConsolidationWorker | None = None
        self._worker_lock = threading.Lock()
        # 进行中的会话（Agent 正在对话，N8）：暂不巩固，会话结束后再整体抽取一次
        self._open: set[tuple[str, str]] = set()
        self._open_lock = threading.Lock()
        # 下面两个同上一把锁。cuemem serve / proxy 启动时之前的进程留下的会话（defer_adoption）：
        # 第一次碰到它们的空间时不接手，启动一个闲置期之后由 adopt_left_open 一起接手
        self._deferred: set[tuple[str, str]] = set()
        # 本进程接手（交给抽取）的会话，按接手的先后最多 HANDED_OVER_KEPT 个：调用方之后又往这个
        # run 里写时重新打开（resume_left_open），与闲置结束的 run 一样
        self._handed_over: dict[tuple[str, str], None] = {}
        # 同一会话的写入按顺序进行（SDK 的 add 在锁里分配发言序号）。按（空间，会话）分到固定的
        # 几十把锁上，不为每个会话建一把：不给 run_id 的 add 每次都是一个新会话
        self._session_locks = [threading.Lock() for _ in range(64)]
        self._gates: dict[str, _ReadGate] = {}  # 空间 → 读写门（见 reading）
        self._gates_guard = threading.Lock()
        self._forget_epochs: dict[str, int] = {}  # 空间 → 遗忘过几次（见 forget_epoch），同上一把锁
        self._traces_expired: date | None = None  # 哪天删过过期的 trace（见 expire_traces）
        self._memories_expired: date | None = None  # 哪天删过过期的记忆（见 expire_memories）

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        http_client: httpx2.Client | None = None,
        on_peak_wait: Callable[[str, datetime], None] | None = None,
    ) -> MemorySystem:
        """按配置组装各组件。http_client 用于测试时注入模拟的网络层；on_peak_wait：wait 策略下
        遇到高峰、开始暂停时通知调用方（每段高峰每个供应商一次）。

        新建的数据目录只给本人（0700，第四轮体检），已经存在的不改：见 store/files.py。

        账本与两个缓存是 best_effort（第七轮体检）：磁盘满了、只读时少记一笔、少缓存一条，记一条
        警告，检索与回答照样返回（以前每个没见过的问题都抛出 database or disk is full，已经付费的
        回复也丢了）。评测与脚本自己建缓存，默认严格：写不进去照样出错。

        split_truncated 在这里打开（第九轮体检）：抽取的回复在输出上限处被截断时把窗口对半分开
        再抽，不再把截断的 JSON 发回去要求改正。评测直接构造 MemorySystem，没有打开。

        向量器是 parallel 的（第九轮体检）：一次调用要发几个向量请求时同时发，最多
        embedding.max_concurrency 个在途。评测自己建向量器（build_embedder 默认不开）。"""
        private_dirs(*storage_dirs(settings))
        paths = settings.paths
        # 数据库、账本与两个缓存打不开时 DatabaseOpenError（一行说明哪个文件，见 opening），并且
        # 关掉已经打开的：以前账本打开了、数据库打不开时账本的连接一直开着（长期运行的 SDK 进程）
        with ExitStack() as opened:
            # 先拿数据库的锁：另一个进程开着它时什么都不打开，本地模式下也先于 Qdrant 的锁报错
            db_lock = lock_database(paths.db)
            opened.callback(unlock_database, db_lock)
            with opening(paths.ledger):
                ledger = Ledger(paths.ledger, best_effort=True)
            opened.callback(ledger.close)
            embedder = build_embedder(
                settings,
                ledger=ledger,
                http_client=http_client,
                cache_best_effort=True,
                parallel=True,
            )
            if isinstance(embedder, CachedEmbedder):
                opened.callback(embedder.cache.close)
            with opening(paths.db):
                db = MemoryDB(paths.db)
            opened.callback(db.close)
            # 记录建库时的向量模型，防止换模型后新旧向量混在一起
            db.check_or_set_meta("embedder", f"{embedder.name}:{embedder.dim}")
            with opening(paths.llm_cache):
                response_cache = ResponseCache(paths.llm_cache, best_effort=True)
            opened.callback(response_cache.close)
            llm = LLMClient(
                settings,
                cache=response_cache,
                ledger=ledger,
                http_client=http_client,
                on_peak_wait=on_peak_wait,
            )
            vectors = VectorStore(
                paths.qdrant,
                dim=embedder.dim,
                url=settings.vector_store.url,
                api_key=settings.vector_store.secret(),
            )
            opened.callback(vectors.close)
            # 图片向量与文本向量共用一个缓存连接：另开一个连接写缓存，文本那边就当缓存被别人改过，
            # 巩固丢掉跨运行留着的镜像（见 build_image_embedder）
            cache = embedder.cache if isinstance(embedder, CachedEmbedder) else None
            system = cls(
                settings,
                db=db,
                vectors=vectors,
                embedder=embedder,
                llm=llm,
                ledger=ledger,
                tracer=TraceSink(paths.traces),
                owns_caches=True,
                split_truncated=True,
                reranker=build_reranker(settings, llm=llm, ledger=ledger, http_client=http_client),
                # 写入与遗忘在媒体库里留标记（见 store/media.py）：进程被杀时 recover_media
                # 收拾原图。评测空间（ephemeral、on_disk）不写：它们的图片记录不在这个数据库里
                media=MediaStore(paths.media, owner=str(paths.db.absolute())),
                image_embedder=build_image_embedder(
                    settings, ledger=ledger, http_client=http_client, cache=cache
                ),
                db_lock=db_lock,
            )
            opened.pop_all()  # 都打开了：之后由 close 关
        return system

    @classmethod
    def ephemeral(
        cls,
        settings: Settings,
        *,
        embedder: TextEmbedder,
        llm: LLMClient,
        ledger: Ledger,
        reranker: Reranker | None = None,
        image_embedder: ImageEmbedder | None = None,
    ) -> MemorySystem:
        """评测用：数据库与向量库都放在内存里，用完即弃；向量缓存与 LLM 缓存由传入的组件共享。"""
        return cls(
            settings,
            db=MemoryDB(None),
            vectors=VectorStore(None, dim=embedder.dim),
            embedder=embedder,
            llm=llm,
            ledger=ledger,
            owns_ledger=False,
            reranker=reranker,
            media=MediaStore(settings.paths.media),
            image_embedder=image_embedder,
        )

    @classmethod
    def on_disk(
        cls,
        settings: Settings,
        directory: Path,
        *,
        embedder: TextEmbedder,
        llm: LLMClient,
        ledger: Ledger,
        reranker: Reranker | None = None,
        image_embedder: ImageEmbedder | None = None,
    ) -> MemorySystem:
        """评测用：每道题（每份对话历史）一个磁盘目录，写入与巩固的结果跨运行复用。

        换了向量模型会在打开时报 ConfigMismatchError，调用方应删掉目录重建。
        """
        db = MemoryDB(directory / "memory.sqlite")
        try:
            db.check_or_set_meta("embedder", f"{embedder.name}:{embedder.dim}")
        except Exception:
            db.close()
            raise
        return cls(
            settings,
            db=db,
            vectors=VectorStore(directory / "qdrant", dim=embedder.dim),
            embedder=embedder,
            llm=llm,
            ledger=ledger,
            owns_ledger=False,
            reranker=reranker,
            media=MediaStore(settings.paths.media),  # 原图在各空间之间共享（按内容哈希存放）
            image_embedder=image_embedder,
        )

    # ---------- 写入 ----------

    def ingest(self, conversation: Conversation, *, consolidate: bool = False) -> IngestReport:
        """在线写入（不调用 LLM），并为新会话登记巩固任务（进行中的会话除外）。

        consolidate=True 时立即同步巩固；否则如果后台线程已启动，就交给它异步完成。
        """
        space_id = conversation.space_id
        sessions = [(s, 0) for s in conversation.sessions]
        skip = self._held(space_id)  # 在事务之外取：open_session 持有它的锁时写数据库
        with start_trace("ingest", self.tracer, space=space_id) as trace:
            # 巩固任务与发言在同一个事务里提交：向量化出错时什么都不留（见 OnlineWriter.writing）
            with self.writer.writing(space_id, [sessions]) as report:
                queued = self.consolidator.enqueue(space_id, skip=skip)
            trace.attrs.update(
                units_added=report.units_added, turns_added=report.turns_added, jobs=queued
            )
        if consolidate:
            self.consolidate(space_id)
        elif self.worker is not None and queued:
            self.worker.submit(space_id)
        return report

    def append(
        self,
        space_id: str,
        session: SessionIn,
        first_idx: int,
        *,
        enqueue: bool = True,
        meta: Sequence[TurnMeta | None] | None = None,
    ) -> IngestReport:
        """往会话里追加发言（Agent 每轮写回新的一问一答，序号从 first_idx 起），在线写入、
        不调用 LLM。会话进行中不登记巩固任务（见 open_session）；enqueue=False 时也不登记
        （SDK 的 infer=False：只记日志，下次 consolidate 时再抽取）。meta：与发言一一对应的
        附加信息（SDK 的 metadata、过期时间与更正目标），不影响抽取。

        要么全部写进去，要么什么都不留：向量化或写向量出错时抛出异常、数据库里什么都没写，
        调用方可以原样重试。"""
        extra = None
        if meta is not None:
            extra = {
                (session.session_id, idx): info
                for idx, (_, info) in enumerate(zip(session.turns, meta, strict=True), first_idx)
                if info is not None
            }
        with self.appending(
            space_id, [(session, first_idx)], enqueue=enqueue, meta=extra
        ) as report:
            return report

    @contextmanager
    def appending(
        self,
        space_id: str,
        pieces: Sequence[tuple[SessionIn, int]],
        *,
        enqueue: bool = True,
        meta: Mapping[tuple[str, int], TurnMeta | None] | None = None,
        log_only: Collection[str] = (),
    ) -> Iterator[IngestReport]:
        """同 append，pieces 是若干段（会话，第一句的序号；导入文件时每段连续的发言一段）。
        几段合成一批一起向量化、写向量（import_batches：每批最多 256 句发言），不再每段一个请求；
        只有一段时（add、append、update、Agent）就是那一批，请求与以前相同。

        with 块里的写入（Agent 的溯源）与发言、巩固任务在同一个事务里提交，块里出错时一起撤销
        （块里只做数据库的写入：事务持有数据库的锁）。meta：（会话，发言序号）→ 附加信息，见
        OnlineWriter.writing。log_only：只写日志、不登记巩固任务的会话（导入文件里
        "infer": false 的会话，同 SDK 的 add(infer=False)）。"""
        sessions = list(dict.fromkeys(s.session_id for s, _ in pieces))
        names = {"session": sessions[0]} if len(sessions) == 1 else {"sessions": sessions}
        skip = self.open_sessions(space_id)  # 在事务之外取：open_session 持有它的锁时写数据库
        queued = 0
        with (
            start_trace("append", self.tracer, space=space_id, **names),
            self.writer.writing(space_id, import_batches(pieces), meta, first_wins=True) as report,
        ):
            if enqueue:
                queued = self.consolidator.enqueue(space_id, sessions, skip=skip | set(log_only))
            yield report
        if queued and self.worker is not None:
            self.worker.submit(space_id)

    # ---------- 进行中的会话（Agent，N8） ----------

    def open_session(self, space_id: str, session_id: str) -> None:
        """标记会话进行中：每轮照常在线写入（可检索），但不登记巩固任务——
        否则半个会话会被抽取一遍，会话结束后整个会话又抽取一遍。

        数据库里另外留一个标记：进程崩溃时没人再结束这个会话，下一个进程据此接手（adopt_open）。
        调用方显式地打开（或结束）之后，本进程接手过的记录（_handed_over）不再算数：否则结束之后
        同名的 add 又被 resume_left_open 重新打开（第五轮体检）。"""
        with self._open_lock:
            self._handed_over.pop((space_id, session_id), None)
            if (space_id, session_id) not in self._open:
                self._open.add((space_id, session_id))
                self.db.set_meta(_open_mark(space_id, session_id), datetime.now().isoformat())

    def close_session(
        self, space_id: str, session_id: str, *, wait: bool = False, submit: bool = True
    ) -> ConsolidationReport | None:
        """会话结束：登记巩固任务；wait=True 时同步巩固并返回报告，否则交给后台线程
        （submit=False 时只登记，下次巩固或后台线程启动时完成）。

        空间里一个会话也没有时（没写过，或者删掉、重置之后还开着的会话在这时收尾）只去掉进行中的
        登记，不登记任务、不巩固，返回空的报告（wait=True）：没有可抽取的，以前这里的巩固还会
        给已经删掉的空间写下一行带着空间 ID 的 consolidate trace（第十轮复审 Q13）。"""
        with self._open_lock:
            self._open.discard((space_id, session_id))
            self._handed_over.pop((space_id, session_id), None)  # 见 open_session
            self.db.delete_meta(_open_mark(space_id, session_id))
        if not self.db.has_sessions(space_id):
            return ConsolidationReport(space_id) if wait else None
        self.consolidator.enqueue(space_id, [session_id])
        if wait:
            return self.consolidate(space_id)
        if submit:
            self.start_worker().submit(space_id)
        return None

    def open_sessions(self, space_id: str) -> set[str]:
        with self._open_lock:
            return {sid for space, sid in self._open if space == space_id}

    def _held(self, space_id: str) -> set[str]:
        """为整个空间登记巩固任务时跳过的会话：进行中的，以及留给调用方接着写、还没接手的
        （defer_adoption）。否则这期间一次巩固（add(wait=True)、end_run(wait=True)）就把后者抽取
        半段，调用方接着写完时又整段再抽取、重放一遍。没有 defer_adoption 时与 open_sessions
        相同。"""
        with self._open_lock:
            return {sid for space, sid in self._open | self._deferred if space == space_id}

    @contextmanager
    def _holding_held(self, space_id: str) -> Iterator[set[str]]:
        """与 _held 相同的会话，拿着进行中会话的锁给出、直到退出：重建在里面清空派生层、重新
        登记任务（Consolidator.rebuild），期间打开、结束的会话等它提交。锁不可重入，里面不能再
        调用 _held 或 open_sessions。"""
        with self._open_lock:
            yield {sid for space, sid in self._open | self._deferred if space == space_id}

    def session_lock(self, space_id: str, session_id: str) -> threading.Lock:
        """往这个会话里写入时持有的锁：从分配发言序号到写完为止。放在系统上而不是 SDK 的
        Memory 上：HTTP 服务、记忆代理与各个集成用 Memory.from_system 包住的是同一个系统。"""
        return self._session_locks[hash((space_id, session_id)) % len(self._session_locks)]

    def reading(self, space_id: str) -> AbstractContextManager[None]:
        """读这个空间的记忆、并把结果写下来（回答写进 LLM 缓存与 trace，Agent 的回复写进日志）时
        持有：可以同时有多个。遗忘等进行中的读取都做完才开始，期间新的读取等它做完——否则回答
        模型还在生成时遗忘清掉了缓存与 trace，回答随后又带着被删的内容写进去。同一线程里可以
        重入。

        锁的顺序：先巩固锁（Consolidator.exclusive），后读写门。遗忘与删除空间按这个顺序拿
        （见 _exclusive）：等后台线程做完这一轮巩固的时候还没拿读写门，这个空间的读取照常进行，
        拿到巩固锁之后才等进行中的读取做完、挡住新的读取。持有读的时候不拿巩固锁：在 reading
        里遗忘、删除空间或巩固（包括 SDK 的 add(wait=True)、update 与 close_session(wait=True)）
        报 RuntimeError，否则它等巩固锁、拿着巩固锁的遗忘等它的读，谁都动不了。"""
        return self._gate(space_id).shared()

    def _not_reading(self, space_id: str) -> None:
        """本线程持有这个空间的读时不能遗忘、删除空间或巩固（见 reading 里锁的顺序）。"""
        if self._gate(space_id).reading_here():
            raise RuntimeError(
                f"持有空间 {space_id!r} 的读取（reading）时不能遗忘、删除空间或巩固："
                "它们要先拿巩固锁，再等进行中的读取做完"
            )

    @contextmanager
    def _exclusive(self, space_id: str) -> Iterator[None]:
        """遗忘与删除空间独占这个空间：先拿巩固锁，再拿读写门（见 reading）。同一线程里可以
        重入（删除空间里的遗忘）。"""
        self._not_reading(space_id)
        with self.consolidator.exclusive(space_id), self._gate(space_id).exclusive():
            yield

    def _gate(self, space_id: str) -> _ReadGate:
        with self._gates_guard:
            return self._gates.setdefault(space_id, _ReadGate())

    def forget_epoch(self, space_id: str) -> int:
        """这个空间在本进程里遗忘过几次（forget 提交了删除、删除空间）。进行中的会话（Agent）记着
        开始或上次同步时的值，每轮在读取（reading）里比一下，变了就先去掉被删的内容再回答（见
        Agent._chat）：不论遗忘经哪个入口（/api/v1、SDK、MCP、reset、集成）、在哪个线程里做。
        只比相等与否：一次遗忘加不止一次（提交时与重放之后各一次，见 forget）。"""
        with self._gates_guard:
            return self._forget_epochs.get(space_id, 0)

    def _bump_forget_epoch(self, space_id: str) -> None:
        """在独占（_exclusive）里调用：提交与加一之间没有读取能开始。"""
        with self._gates_guard:
            self._forget_epochs[space_id] = self._forget_epochs.get(space_id, 0) + 1

    def write_note(self, trace: Trace, *, since: int | None = None, wait: bool = False) -> bool:
        """写一条不经 start_trace、由调用方自己拿着的 trace（记忆代理的 proxy、proxy_close 与
        note_event 的单事件行，第十轮体检 Q13），属性里要有 space。返回写了没有。

        在这个空间的读取（reading）里判断与写：与遗忘、删除空间错开。空间刚删掉、现在还是空的时候
        不写（since 是调用方开始时的 forget_epoch：之后没遗忘过，或者空间里现在有会话才写；
        None 时只看有没有会话）：不然删除空间清掉全部 trace 之后，一个晚到的事件又留下一行写着
        这个空间的记录。删过之后用户的话又把空间建起来了的照写（那句话自己的 append trace 也在）。

        wait=False：这个空间正在遗忘时不等、不写（各集成在事件循环里、拿着自己的锁时调用，
        不能等一次重放）；True：等它做完（记忆代理在请求线程的末尾调用，不拿着别的锁）。本线程
        已经拿着这个空间的读或独占时照常写（读可以重入，遗忘自己的读直接通过）。
        不抛出：trace 只是排查用的记录。"""
        space = trace.attrs.get("space")
        if self.tracer is None or not isinstance(space, str):
            return False
        try:
            gate = self._gate(space)
            with gate.shared() if wait else gate.shared_now() as free:
                if free is False:
                    return False
                if since != self.forget_epoch(space) and not self.db.has_sessions(space):
                    return False
                trace.finish()
                write_trace(self.tracer, trace)
                return True
        except Exception:
            logger.debug("trace %s 没写成", trace.name, exc_info=True)
            return False

    def note_event(
        self, space_id: str, kind: str, *, since: int | None = None, **data: Any
    ) -> None:
        """记一个事件（各集成的失败与丢弃）：在某个 trace 里时记到它上面，否则单独写一行只有这一个
        事件的 trace（core.trace.note），照 write_note 的规则（since 见那里；这个空间正在遗忘时
        不写）。data 里不能有提问、回答、记忆 ID 与出错的原文（用 core.trace.error_fields）。"""
        if current_trace() is not None or self.tracer is None:
            note(self.tracer, kind, space=space_id, **data)
            return
        trace = Trace(kind, space=space_id)
        trace.add_event(kind, **data)
        self.write_note(trace, since=since)

    def adopt_open(self, space_id: str, keep: Collection[str] = (), *, start: bool = True) -> int:
        """接手之前的进程留下的进行中的会话：进程崩溃（没来得及 close_session）时，它们没有
        登记巩固任务，也没人再结束它们。数据库里有标记、本进程里却不在进行中的会话（keep 除外：
        调用方马上要接着写），登记任务、交给后台线程，去掉标记。返回接手的会话数。
        start=False：没有后台线程时只登记、不为此启动它（SDK 的 background=False）。

        只认标记，不碰没有任务的其他会话：SDK 的 infer=False 写入的会话本来就不该抽取。
        记忆代理、SDK 与 HTTP 服务第一次碰到一个空间时各调用一次（同一个数据库同时只有一个
        进程在写时，本进程里不在进行中的就是之前的进程留下的）；cuemem serve 与 cuemem proxy
        启动一个闲置期之后再对全部空间调用一次（adopt_left_open），在那之前不接手启动时就留着的
        （defer_adoption）。接手的记下来：调用方之后又往里写时重新打开（resume_left_open）。"""
        prefix = _open_mark(space_id)
        with self._open_lock:
            live = {sid for space, sid in self._open if space == space_id} | set(keep)
            marked = [key.removeprefix(prefix) for key in self.db.meta_keys(prefix)]
            leftover = [
                sid for sid in marked if sid not in live and (space_id, sid) not in self._deferred
            ]
            if not leftover:
                return 0
            self.consolidator.enqueue(space_id, leftover)
            for sid in leftover:
                self.db.delete_meta(_open_mark(space_id, sid))
                self._handed_over[(space_id, sid)] = None
            while len(self._handed_over) > HANDED_OVER_KEPT:  # 最早接手的不再记着
                del self._handed_over[next(iter(self._handed_over))]
        if start or self.worker is not None:
            self.start_worker().submit(space_id)
        return len(leftover)

    def defer_adoption(self) -> int:
        """cuemem serve 与 cuemem proxy 启动时调用（api.app._adopt_after）：现在有标记、本进程里
        却不在进行中的会话（之前的进程留下的），第一次碰到它们的空间时（adopt_open）不接手，留给
        调用方在一个闲置期里接着写（Memory._resume），之后由 adopt_left_open 一起接手。以前只有
        重启之后第一个碰到这个空间的 add 写的那个 run 留着：同一个用户的另一个 run、界面开的会话、
        记忆代理的请求都先 adopt_open，把这个用户别的 run 交给抽取，调用方接着写时每一句又要整段
        再抽取、把整个空间重放一遍（第四轮复审）。本地的 SDK 与命令行不调用，照旧第一次碰到时
        接手。返回记下的会话数。"""
        with self._open_lock:
            for key in self.db.meta_keys(_OPEN_MARKS):
                parsed = _parse_open_mark(key)
                if parsed is not None and parsed not in self._open:
                    self._deferred.add(parsed)
            return len(self._deferred)

    def adopt_left_open(self) -> int:
        """接手全部空间里之前的进程留下的进行中的会话（每个有标记的空间各 adopt_open 一次），
        返回接手的会话数。cuemem serve 与 cuemem proxy 启动之后过一个闲置期调用一次（见
        api.app._adopt_after），连同 defer_adoption 留着的：以前只在 SDK、HTTP 服务与记忆代理第一次
        碰到一个空间时接手，/api/v1 的 search、MCP 与界面的浏览都不接手，之后没人再写的空间里的
        会话一直不抽取。与 adopt_open 一样，只在同一个数据库同时只有一个进程在写时才对。"""
        with self._open_lock:
            self._deferred.clear()
        spaces: set[str] = set()
        for key in self.db.meta_keys(_OPEN_MARKS):
            parsed = _parse_open_mark(key)
            if parsed is not None:
                spaces.add(parsed[0])
        return sum(self.adopt_open(space) for space in sorted(spaces))

    def can_resume_left_open(self, space_id: str, session_id: str) -> bool:
        """resume_left_open 现在会不会重新打开这个会话（只看，不改任何东西）：Memory._resume 在
        run 的上限（max_open_runs）已满时据此决定拒绝，还是照普通的会话写。"""
        key = (space_id, session_id)
        with self._open_lock:
            if key in self._open:
                return False
            return (
                self.db.get_meta(_open_mark(space_id, session_id)) is not None
                or key in self._handed_over
            )

    def resume_left_open(self, space_id: str, session_id: str) -> bool:
        """接着写之前的进程留下、还开着的会话（cuemem serve 停止或崩溃时没有结束的 /api/v1 的
        run）：数据库里有它的标记、本进程里却不在进行中时，在本进程里重新算作进行中（标记留着），
        返回 True；已经在进行中或没有标记时 False。不接手（adopt_open）：接手就是交给抽取，调用方
        接着写的每一句又要把整段重新抽取、把整个空间重放一遍（见 Memory._resume）。

        本进程接手过、标记已经去掉的（启动一个闲置期之后调用方才回来，或者第一次碰到这个空间时
        接手的）同样重新打开（重新写上标记），与闲置结束的 run 一样：结束时整段再抽取一次、重放
        一次，不是每写一句都这样（第四轮复审）。"""
        key = (space_id, session_id)
        with self._open_lock:
            if key in self._open:
                return False
            mark = _open_mark(space_id, session_id)
            if self.db.get_meta(mark) is None:
                if key not in self._handed_over:
                    return False
                self.db.set_meta(mark, datetime.now().isoformat())
            self._handed_over.pop(key, None)
            self._deferred.discard(key)
            self._open.add(key)
            return True

    def consolidate(
        self, space_id: str, *, rebuild: bool = False, strict: bool = False
    ) -> ConsolidationReport:
        """执行待处理的巩固任务。rebuild=True（或抽取逻辑版本变化）时先清空派生记忆再全部重放。

        strict=True 时有会话抽取失败就抛出异常（评测用：宁可整题重试，也不要残缺的记忆）。

        进行中的会话拿到锁之后再读（重建时在清空之后读，见 Consolidator.rebuild）：等锁可能要等
        后台线程做完一整轮巩固，这期间新开的会话不能被抽取半段，结束的会话也不能没有任务。

        不能在这个空间的 reading 里调用（RuntimeError，见 reading 里锁的顺序）。
        """
        self._not_reading(space_id)
        with (
            self.consolidator.exclusive(space_id),  # 清空重建不能和后台线程的巩固交错
            start_trace("consolidate", self.tracer, space=space_id) as trace,
        ):
            if rebuild or self.consolidator.stale(space_id):
                self.consolidator.rebuild(space_id)
            self.db.retry_failed_jobs(space_id)
            self.consolidator.enqueue(space_id, skip=self._held(space_id))
            report = self.consolidator.run(space_id)
            trace.attrs.update(report.as_dict())
        if strict and report.failed:
            raise ConsolidationError(f"{len(report.failed)} 个会话抽取失败：{report.failed[:5]}")
        return report

    def reindex(self, space_id: str, *, only_missing: bool = True) -> dict[str, int]:
        """按数据库补齐向量库：数据库里有、向量库里没有的记忆单元重新向量化写进去，向量库里有、
        数据库里没有的点删掉；图片（开了图片向量时）同样处理。返回各项的个数：每种单元补上几个
        （round、fact、summary、entity、image、image_iso）、images（图片）、orphans 与
        image_orphans（删掉的多余的点）、missing_files（原图不在了、补不上的图片），以及事实表里
        找不到、补不上的事实单元 facts_missing（没有时不列）。

        向量库丢了、坏了，或者与数据库不是同一时刻的备份时用（cuemem reindex）：向量都能从
        数据库推出来。以前只有 consolidate(rebuild=True)，它只重建派生记忆（"轮"的向量补不回来），
        没有缓存时还要重新调用 LLM。这里不调用 LLM、不碰任务与事实表；向量化的是当初写入时的同样
        文本（向量缓存按单条文本命中，不发请求）与同样的原图，payload 与写入时相同（unit_payload：
        事实的 current 与 subject_id 取自事实表）。only_missing=False（--full）全部重新写一遍。

        拿着与遗忘相同的独占（巩固锁与读写门）。在线写入不拿空间的锁、先写向量后提交：正在写
        的点（OnlineWriter.in_flight）不算多余的。读取的顺序（先列向量库，再看正在写的，最后读
        数据库）保证：列出来时还没提交的点，读数据库时要么已经提交，要么还登记着。

        不能在这个空间的 reading 里调用（RuntimeError，与遗忘相同）。"""
        with self._exclusive(space_id):
            stored = set(self.vectors.unit_ids(space_id))
            images = self.image_embedder is not None
            stored_media = set(self.vectors.media_ids(space_id)) if images else set()
            flying = self.writer.in_flight(space_id)
            units = self.db.list_units(space_id)
            media = self.db.get_media(space_id) if images else []

            report: dict[str, int] = {}
            todo = [u for u in units if not only_missing or u.id not in stored]
            for start in range(0, len(todo), REINDEX_BATCH):
                chunk = todo[start : start + REINDEX_BATCH]
                # 事实的 current 与 subject_id 取自事实表（按批查：IN 列表有上限）；表里没有的
                # 补不上（current 不能猜）
                fact_ids = [u.id for u in chunk if u.kind == "fact"]
                facts = {f.id: f for f in self.db.get_facts(space_id, ids=fact_ids)}
                kept = [u for u in chunk if u.kind != "fact" or u.id in facts]
                if len(kept) < len(chunk):
                    report["facts_missing"] = (
                        report.get("facts_missing", 0) + len(chunk) - len(kept)
                    )
                chunk = kept
                if not chunk:
                    continue
                # sparse 照 batch 原样传：VectorStore.upsert 不写空的 sparse，与巩固把缺的换成空的
                # SparseVector 写进去的结果相同
                batch = self.embedder.embed([u.text for u in chunk], "document")
                self.vectors.upsert(
                    space_id,
                    [u.id for u in chunk],
                    batch.dense,
                    batch.sparse,
                    [unit_payload(u, facts.get(u.id)) for u in chunk],
                )
                for unit in chunk:
                    report[unit.kind] = report.get(unit.kind, 0) + 1
            known = {u.id for u in units}
            orphans = sorted(stored - known - flying)
            self.vectors.delete(space_id, orphans)
            report["orphans"] = len(orphans)

            if self.image_embedder is not None:
                wanted = [m for m in media if not only_missing or m.id not in stored_media]
                readable = [m for m in wanted if Path(m.path).is_file()]
                report["missing_files"] = len(wanted) - len(readable)
                for start in range(0, len(readable), REINDEX_BATCH):
                    chunk_media = readable[start : start + REINDEX_BATCH]
                    vectors = self.image_embedder.embed_images([Path(m.path) for m in chunk_media])
                    self.vectors.upsert_images(
                        space_id,
                        [m.id for m in chunk_media],
                        vectors,
                        [media_payload(m) for m in chunk_media],
                    )
                report["images"] = len(readable)
                stray = sorted(stored_media - {m.id for m in media} - flying)
                self.vectors.delete_images(space_id, stray)
                report["image_orphans"] = len(stray)
        return report

    def start_worker(self) -> ConsolidationWorker:
        """启动后台巩固线程（consolidation.background_workers 个，同时巩固几个空间）：此后
        ingest 只登记任务，巩固在后台完成。

        第一次启动时接着做上次没做完的：进程退出、崩溃或关闭超时时还待处理的任务，以及失败
        次数还没到上限的任务，所在的空间都提交一遍。"""
        with self._worker_lock:
            if self.worker is None:
                self.worker = ConsolidationWorker(
                    self.consolidator,
                    tracer=self.tracer,
                    threads=self.settings.consolidation.background_workers,
                )
                for space_id in self.db.spaces_with_work(PIPELINE_VERSION, MAX_ATTEMPTS):
                    self.worker.submit(space_id)
            return self.worker

    def forget(
        self,
        space_id: str,
        *,
        session_ids: Sequence[str] = (),
        turn_ids: Sequence[str] = (),
        follow_citations: bool = True,
        restated_turn_ids: Sequence[str] = (),
        report_rebuild_errors: bool = False,
    ) -> ForgetReport:
        """遗忘（被遗忘权）：删除原始轮次，并清除由它们派生出的一切（D-021）。

        派生记忆是原始日志的函数，所以遗忘 = 从日志里删除 + 用剩下的日志重放派生记忆：
        事实、实体、摘要、核心记忆都重新生成；被删内容取代过的旧事实会自动恢复为当前有效。
        同时清理缓存与 trace：被删会话的抽取结果、该空间的回答缓存、不再出现的文本的向量、
        被删发言的查询向量，以及含有被删原话或看过被删记忆的 trace（连同其提问的查询向量）。

        对账与实体消歧的缓存（请求里列着别的会话的事实与实体）不再整个删掉、重放时全部重新
        请求：重放之后只留下重放时原样用到的条目，其余删掉。重放的每个请求都是从剩下的日志
        算出来的，缓存键是请求的哈希，命中就说明条目的请求与它逐字相同，里面不会有被删的
        内容；列过被删的事实或实体、或者剩下的日志已经算不出来的条目，重放用不到，都删掉。
        这样只有输入真的变了的对账与消歧（被删会话之后、候选里有过它的内容的那些）要重新请求。
        不按会话给条目打标签：实体的描述可能来自好几个会话，库里没有记它的出处。

        follow_citations（N8）：助手后来的回复如果引用过要删的记忆，它就复述了被删的信息，
        那一轮也一起删，并继续往下追（溯源表记录了每次回复引用了什么）。

        restated_turn_ids（D-051）：按内容找到的转述，一起删，但不从它们出发沿引用扩散。
        它们只是顺带透露了被删的信息，所在那一轮里别的内容（用户在同一轮说的另一件事、
        由此抽出的事实、后来引用这些事实的回复）不是要删的。

        整个过程持有这个空间的巩固锁（Consolidator.exclusive）：后台线程正在巩固时先等它做完，
        否则它会把由被删轮次抽出的事实、向量与缓存写回来。进行中的回答、检索与 Agent 的对话
        也先等它们做完（reading），否则它们随后把看过的被删内容写进缓存、trace 与日志。先拿
        巩固锁、后拿读写门（见 reading）：等后台巩固的时候读取照常进行，以前先拿读写门，这个
        空间的每次读取都要等整轮巩固做完（可能是几分钟的导入、重放或限流退避）。不能在这个空间
        的 reading 里调用（RuntimeError）。

        分三段，出错时各有去处：
        - 先做要联网的（向量接口、向量库），数据库不动：受影响会话按剩下的发言重建的"轮"向量化、
          写进向量库，再删掉要失去记录的向量（换掉的"轮"、派生记忆、被删的图片）。出错时什么都没
          删，异常照常抛出（report_rebuild_errors 也一样），可以原样重试；LLM 缓存也还没动。
        - 再在一个事务里换上新的"轮"、删发言（连同图片记录、溯源与附加信息）、清空派生层、按原来的
          任务重新登记（Consolidator.requeue）。以前这几步各自提交、夹着联网的向量化：中途出错时
          发言删了，由它们抽出的事实却还是当前有效的、还检索得到，剩下的发言没有"轮"，重试找不到
          要删的发言，按事实 ID 再删也回"已删除"。事务出错（例如磁盘满）时一起撤销，日志与派生层
          都没动，标记的对账与消歧条目原样留下；在它之前已经删掉的（受影响会话的抽取与这个空间的
          回答缓存、派生记忆的向量）在原样重试的重放里补上，在那之前检索不到这些派生记忆。
        - 提交之后删原图文件、从剩下的日志重放派生记忆，再清理 trace、向量缓存与 LLM 缓存。重放失败
          （例如对账时余额不足）时照样清理（标记的条目只留下重放已经用到的），再把异常抛出去：原始
          日志已经删了，重试时找不到要删的发言。没做完的巩固任务留着：有后台线程时交给它，按退避
          补齐（逐个会话的抽取失败不抛出，同样交给它），否则下次巩固时补齐。
          report_rebuild_errors=True 时不抛出，写在报告的 rebuild_error 里：HTTP 接口、MCP、SDK 与
          各集成据此说明删除已经做了、只是派生记忆要等下次巩固（以前它们把供应商的出错照搬成
          "遗忘失败"，调用方以为没删）。

        快速路径（第七轮体检）：整段删掉的会话在派生层里什么都没留下（_inert_sessions：没有事实、
        没有新建或关联的实体，空间里没有待处理的任务，别的会话巩固之后没有再追加发言；update()
        抽不出事实的更正、infer=False 只记了日志的会话（第八轮体检）就是这样）时，
        事务里不清空派生层，只删这几个会话的片段、摘要与任务（MemoryDB.drop_inert_sessions），
        不重放；对账与消歧的缓存原样留着。结果与重放相同（tests/test_forget_fast.py），trace
        记 fast_path。
        """
        started = time.perf_counter()
        with (
            # 先巩固锁：等后台巩固时读取照常；再读写门：清理在进行中的读取做完之后开始
            self._exclusive(space_id),
            start_trace("forget", self.tracer, space=space_id) as trace,
        ):
            targets, cascaded = self._forget_targets(
                space_id, session_ids, turn_ids, follow_citations, restated_turn_ids
            )
            affected = sorted({t.session_id for t in targets})
            if not targets:
                return ForgetReport(space_id, 0, [], 0, 0, 0, 0, 0.0)
            facts = self.db.get_facts(space_id)
            # 只读受影响会话的"轮"与派生记忆的文本（以前每次遗忘把整个空间的记忆单元解出来两遍：
            # 5 万轮的空间删一个会话 4.2 秒）。别的会话的"轮"这次不动，它们的文本一直在，
            # 本来就不会被清理
            old_rounds = self.db.list_units(space_id, kinds=["round"], session_ids=affected)
            texts_before = {u.text for u in old_rounds}
            texts_before.update(self.db.unit_texts(space_id, kinds_not=["round"]))
            doomed = {t.id for t in targets}
            doomed_media = self.db.get_media(space_id, turn_ids=[t.id for t in targets])
            # 被删内容的记忆 ID：含有被删发言的轮、由它们抽出的事实、其中的图片（trace 按 ID
            # 记着回答模型看过哪些记忆）
            refs = {u.id for u in old_rounds if doomed & set(u.source_turn_ids)}
            refs |= {f.id for f in facts if doomed & set(f.source_turn_ids)}
            refs |= {m.id for m in doomed_media}
            # 整段删掉的会话什么都没留下时不重放（第七轮体检）：只删它们的片段、摘要与任务
            fast = self._inert_sessions(space_id, affected, doomed, facts, doomed_media, refs)

            # 1. 联网的几步，数据库不动：先写新"轮"的向量（库里有记录，向量就一定在），再删要失去
            #    记录的向量（与以前删旧"轮"相同，先删向量、后删记录）。出错时什么都没删
            new_rounds = self.writer.prepare_rounds(space_id, affected, doomed)
            kept = {u.id for u in new_rounds}
            if fast:  # 只有这几个会话的摘要要失去记录，别的派生记忆都留着
                summaries = self.db.list_units(space_id, kinds=["summary"], session_ids=affected)
                derived = [u.id for u in summaries]
            else:
                derived = self.db.derived_unit_ids(space_id)
            self.vectors.delete(space_id, [u.id for u in old_rounds if u.id not in kept] + derived)
            self.vectors.delete_images(space_id, [m.id for m in doomed_media])

            # 2. LLM 缓存，在删日志之前：受影响会话的抽取与回答、遗忘时的复述检查（见
            #    restating_turns）直接删；对账与消歧的条目先标记，重放之后只留下重放时原样用到的
            #    （见上面的说明）。标记写在库里，进程中途退出时下次打开缓存就全部删掉
            cache = self.llm.cache
            held = scope(space_id, "consolidate")
            reused: set[str] = set()  # 重放时命中过的缓存键
            llm_purged = 0
            if cache is not None:
                parts = [f"session:{sid}" for sid in affected] + ["ask", "forget"]
                llm_purged = sum(cache.delete_scope(scope(space_id, p)) for p in parts)
                if not fast:  # 快速路径不重放：对账与消歧的条目都还是剩下的日志算得出来的
                    cache.hold(held)
            # 要删的原图先记下标记（第七轮体检）：提交之后、删原图之前进程被杀掉时，之后的
            # recover_media 按它删掉；不然记录没了，再也找不到这个文件
            marks: list[Path] = []
            if self.media is not None and doomed_media:
                try:
                    marks = self.media.mark_deleting((m.sha256, Path(m.path)) for m in doomed_media)
                except BaseException:  # 写不了标记（磁盘满）：什么都没删，标记的缓存条目原样留下
                    if cache is not None and not fast:
                        cache.release(held)
                    raise
            images_done = False  # 原图都删掉了（没删掉的标记留给 recover_media）
            committed = False
            try:
                # 3. 一个事务：换上新的"轮"，删发言，清空派生层，按原来的任务重新登记。进行中的
                #    会话在它的锁里读、拿着锁直到提交（与 open_session 相同，先这把锁、后数据库）：
                #    否则期间结束的会话登记的任务被清空，没人补上。锁里不能调用 open_sessions
                with self._open_lock:
                    skip = {sid for space, sid in self._open if space == space_id}
                    with self.db.transaction() as conn:
                        before = [] if fast else self.db.get_jobs(space_id)
                        self.db.delete_units(space_id, [u.id for u in old_rounds])
                        if new_rounds:
                            self.db.add_units(new_rounds)
                        deleted = self.db.delete_turns(space_id, [t.id for t in targets])
                        # add 的 idempotency_key 写下过这些发言的只留墓碑（第六轮体检）
                        self.db.add_key_forget(conn, space_id, doomed)
                        if fast:
                            removed = self.db.drop_inert_sessions(space_id, affected)
                        else:
                            removed = self.db.clear_derived(space_id)
                            self.consolidator.requeue(space_id, before, skip)
                committed = True
                if fast:
                    trace.attrs.update(fast_path=True)
                # 还在独占里：之后的读取（进行中的会话的下一轮）都看得到这次遗忘。之后重建出错
                # 抛出时也已经加过：日志已经删了。重放之后再加一次（见下面的 finally）
                self._bump_forget_epoch(space_id)
                if self.worker is not None:  # 后台巩固记下的出错可能引着被删的内容
                    self.worker.drop(space_id)

                # 4. 原图文件（没有别处引用的），期间新写的派生向量（通常没有），再从剩下的日志
                #    重放。出错时任务都还在，下面的清理照样做完
                failed: Exception | None = None
                images_deleted = images_left = 0
                try:
                    images_deleted, images_left = self._delete_image_files(doomed_media)
                    images_done = images_left == 0
                    self.vectors.delete(space_id, sorted(set(removed) - set(derived)))
                    if not fast:
                        with cache.recording(reused) if cache is not None else nullcontext():
                            self.consolidator.run(space_id)  # 没有待处理的任务时什么都不做
                except Exception as exc:  # 清理照样做完（下面的 finally），之后再抛出或写进报告
                    failed = exc
                finally:
                    # 5. trace：属性里有被删原话的条目（提问、回答原文），以及检索时给回答模型
                    #    看过被删记忆的条目（回答可能复述了它，trace 里却没有原话）。带图的发言
                    #    另外按去掉图片标记的文字找：记忆代理拿消息里的文字部分做检索查询。
                    #    出错时记警告、不抛出（D-070 T5）：以前这里的 OSError 跳过了下面清理向量
                    #    缓存的一步，调用方以为没删，重试又找不到要删的发言，再也清不掉
                    texts = [t.text for t in targets]
                    texts += [_without_images(t) for t in texts if "<image>" in t]
                    try:
                        traces_removed, questions, traces_left = self._remove_traces(
                            space_id, texts, refs
                        )
                    except Exception:
                        logger.warning(
                            "遗忘 %s：trace 没能清理，里面可能还有被删的内容",
                            space_id,
                            exc_info=True,
                        )
                        traces_removed, questions, traces_left = 0, [], ["*"]

                    # 6. 向量缓存（向量本身也可能泄露原文）：已不在记忆里的文本；被删发言与上面
                    #    那些 trace 里的查询（代理与 Agent 拿用户的原话做检索查询）的查询向量，连同
                    #    以文搜图的；没有别的记录再用的被删图片的向量（与删原图同一个规则）。重放
                    #    失败时派生记忆只重建了一部分，多删的向量下次巩固时重新算。出错时（磁盘满、
                    #    与评测共用的 embed.sqlite 被锁住）同样记警告、不抛出（第四轮复审）：以前
                    #    从提交之后抛出，跳过了 scrub，重试找不到要删的发言，第 5 步又已经删了 trace
                    #    （提问只记在那里），这些向量再也清不掉。没清理的不重试
                    embed_purged = 0
                    try:
                        # 不再出现的文本：先去掉重放之后的派生记忆与受影响会话的"轮"里还有的，
                        # 剩下的（通常只是被删的那几轮与事实）再到整个空间里查一遍
                        gone = texts_before - set(self.db.unit_texts(space_id, kinds_not=["round"]))
                        gone -= {
                            u.text
                            for u in self.db.list_units(
                                space_id, kinds=["round"], session_ids=affected
                            )
                        }
                        gone -= self.db.existing_texts(space_id, gone)
                        if isinstance(self.embedder, CachedEmbedder):
                            embed_purged = self.embedder.purge(sorted(gone))
                        embed_purged += self._purge_queries([*texts, *questions])
                        if isinstance(self.image_embedder, DashScopeMultimodalEmbedder):
                            unused = {m.sha256 for m in doomed_media}
                            unused = {d for d in unused if not self.db.media_sha_in_use(d)}
                            embed_purged += self.image_embedder.purge(image_digests=sorted(unused))
                    except Exception:
                        logger.warning(
                            "遗忘 %s：向量缓存没能清理，里面可能还有被删内容的向量",
                            space_id,
                            exc_info=True,
                        )
                        trace.attrs.update(embed_cache_left=True)
                    # 7. Claude 记忆工具的文件（第七轮体检）：笔记被删了的文件去掉，与工具下次
                    #    打开时（_own）做的相同；以前要等工具再打开这个空间，不再打开就一直留着
                    self._prune_claude_store(space_id, doomed, trace)
                    try:  # 两种缓存在删除时各自截断 WAL（见 delete_scope、delete_many）
                        self.db.scrub()
                    except Exception:
                        logger.warning(
                            "遗忘 %s：记忆库的 WAL 没能截断，被删的内容暂时还在 WAL 里",
                            space_id,
                            exc_info=True,
                        )
            finally:  # 中途出错时重放用到的更少，删得更多
                if self.media is not None:  # 没提交时记录都在，标记也不要了
                    self.media.unmark_deleting(marks, done=images_done or not committed)
                if cache is None or fast:
                    pass
                elif committed:
                    llm_purged += cache.settle(held, reused)
                else:  # 事务没提交：日志与派生层都没动，标记的条目原样留下
                    cache.release(held)
                if committed:
                    # 重放之后再加一次（还在独占里）：提交时加过的那次之后、重放做完之前，不在
                    # 读取里的同步（Agent.start、ChatService.forget 之后的 prune）取到的是清空的
                    # 画像，记下的却已经是新的次数，下一轮不会再同步。再加一次，它们的下一轮在
                    # 读取里重取重建好的画像（第四轮复审）
                    self._bump_forget_epoch(space_id)
                    # 重放没做完（抛出了，或有会话抽取失败）：交给后台线程
                    self._hand_over(space_id)
            if images_left:
                trace.attrs.update(images_left=images_left)
            if traces_left:  # 还有该删的 trace 的文件（"*"：没清理完、不知道是哪些）
                trace.attrs.update(traces_left=traces_left)
            if failed is not None and not report_rebuild_errors:
                raise failed
            report = ForgetReport(
                space_id=space_id,
                turns_deleted=deleted,
                sessions_affected=affected,
                facts_before=len(facts),
                facts_after=len(self.db.get_facts(space_id)),
                embed_cache_purged=embed_purged,
                llm_cache_purged=llm_purged,
                elapsed_ms=(time.perf_counter() - started) * 1000,
                images_deleted=images_deleted,
                cascaded=cascaded,
                traces_removed=traces_removed,
                rebuild_error=_error_text(failed) if failed is not None else None,
            )
            trace.attrs.update(turns_deleted=deleted, sessions=affected, cascaded=cascaded)
            if report.rebuild_error:
                trace.attrs.update(rebuild_error=report.rebuild_error)
        return report

    def _prune_claude_store(
        self, space_id: str, turn_ids: Collection[str] | None, trace: Any | None
    ) -> None:
        """清理数据目录下 Claude 记忆工具的存储（claude_memory.sqlite，第七轮体检）：turn_ids
        为 None 时删掉这个空间的一切（删除空间），否则去掉笔记在这些发言里的文件。存储不存在时
        什么都不做（不建）。在提交之后调用：出错时记警告、不抛出，trace 记 claude_memory_left。"""
        from cuemem.integrations._claude_store import STORE_NAME, prune_turns, purge_space

        store = self.settings.paths.db.parent / STORE_NAME
        try:
            if turn_ids is None:
                purge_space(store, space_id)
            else:
                prune_turns(store, space_id, turn_ids)
        except Exception:
            logger.warning(
                "遗忘 %s：Claude 记忆工具的文件没能清理，%s 里可能还有被删的内容",
                space_id,
                store,
                exc_info=True,
            )
            if trace is not None:
                trace.attrs.update(claude_memory_left=True)
            else:
                record_event("claude_memory_left", space=space_id)

    def _inert_sessions(
        self,
        space_id: str,
        affected: Sequence[str],
        doomed: set[str],
        facts: Sequence[Fact],
        doomed_media: Sequence[MediaItem],
        refs: Collection[str],
    ) -> bool:
        """遗忘能不能走快速路径（第七轮体检）：要删的会话整段删掉，而且它们在派生层里什么都
        没留下，从剩下的日志重放得到的派生记忆与现在的只差它们的片段、摘要与任务。以前 update()
        的更正抽不出事实时也把整个空间清空重放（2 万轮的空间约 59 秒，期间这个用户的读取都在
        等）。在遗忘的独占里调用。全部成立才是 True：

        - 受影响的会话的每一句都在要删的里面（只删一部分时剩下的要重新抽取）；
        - 没有要删的图片，没有事实出自要删的发言；
        - 每个有任务的受影响会话恰好有一个没被取代的任务：已完成，统计里没有事实（facts 为 0，
          合并与重复也不算），没有新建或关联实体，不是内容审核跳过的；
        - 没有任何任务的受影响会话（infer=False 只记了日志，第八轮体检）：重放不为它登记任务、
          它什么都不贡献，只要它不在进行中、也没有进行中的标记（之前的进程留下、等着接手的）；
        - 整个空间没有待处理或失败的任务，派生记忆没有过期（stale），之前的重建做完了，别的会话
          巩固之后没有再追加发言（Consolidator.changed_sessions：infer=False 追加的不登记任务，
          重放却会按现在的内容重新抽取，第八轮体检）：重放除了跳过这几个会话不会做别的；
        - 没有别的发言引用过被删的记忆（沿引用扩散的已经在要删的里面，只删一部分会话不成立）；
        - 删掉之后说话人（核心记忆按他们挑实体）不变；没有巩固过的会话正在进行中。

        与重放的差别只在 LLM 缓存：重放用不到的对账与消歧条目留着。这几个会话没有发过对账与
        消歧请求（没有事实、没有关联实体），条目里不会有它们的内容。"""
        if not affected or doomed_media:
            return False
        if any(doomed.intersection(f.source_turn_ids) for f in facts):
            return False
        if any(t.id not in doomed for t in self.db.turns_of(space_id, session_ids=affected)):
            return False
        sessions = set(affected)
        own: dict[str, list[dict[str, Any]]] = {}
        others: list[dict[str, Any]] = []
        with_jobs: set[str] = set()
        for job in self.db.get_jobs(space_id):
            if job["status"] not in ("done", "superseded"):
                return False
            with_jobs.add(job["session_id"])
            if job["session_id"] not in sessions:
                others.append(job)
            elif job["status"] == "done":
                own.setdefault(job["session_id"], []).append(job)
        jobless = [sid for sid in affected if sid not in with_jobs]
        if jobless:  # 只记了日志的会话（infer=False）：进行中或留着进行中的标记时照旧重放
            with self._open_lock:
                live = self._open | self._deferred
                if any((space_id, sid) in live for sid in jobless):
                    return False
            if any(self.db.get_meta(_open_mark(space_id, sid)) is not None for sid in jobless):
                return False
        for sid in affected:
            if sid not in with_jobs:
                continue
            jobs = own.get(sid, [])
            if len(jobs) != 1:
                return False
            stats = jobs[0]["stats"]
            if "skipped" in stats or any(
                stats.get(k, 1) != 0 for k in ("facts", "entities_created", "entities_linked")
            ):
                return False
        if self.consolidator.stale(space_id):
            return False
        # 别的会话巩固过之后又用 infer=False 追加了发言（第八轮体检）：重放按现在的内容重新登记、
        # 重新抽取它，这里不碰它就不一样
        if self.consolidator.changed_sessions(space_id, others):
            return False
        if self.db.get_meta(f"consolidation:{space_id}") == REBUILD_PENDING:
            return False
        if any(t not in doomed for t in self.db.citing_turns(space_id, sorted(refs))):
            return False
        if self.db.speakers(space_id) != self.db.speakers(space_id, without_sessions=affected):
            return False
        # 进行中、巩固过的会话：重放时跳过它（requeue 的 skip），它的派生记忆暂时没了；这里
        # 不碰它会不一样，所以照旧重放
        with self._open_lock:
            return not any(space == space_id and sid in with_jobs for space, sid in self._open)

    def _delete_image_files(self, items: Sequence[MediaItem]) -> tuple[int, int]:
        """遗忘提交之后删掉被删图片的原图文件：没有别的记录引用、本进程里也没有正在写入它的。
        返回（删掉的，没删掉的）张数。删不掉（没有权限、只读的文件系统）时记一条警告、接着删
        别的，不中断重放与清理：记录已经删了，之后的遗忘找不到这个文件，要手动删。"""
        if self.media is None:
            return 0, 0
        deleted = left = 0
        in_use = self.db.media_sha_in_use
        for item in items:  # 本进程里正在写入同一张图的，文件留给它
            path = Path(item.path)
            try:
                deleted += int(self.media.delete_unused(path, item.sha256, in_use))
            except OSError:
                left += 1
                logger.warning(
                    "遗忘：被删图片的原图 %s 没能删掉（记录已经删了，之后的遗忘找不到它），"
                    "请手动删除",
                    path,
                    exc_info=True,
                )
        return deleted, left

    def recover_media(self) -> tuple[int, int]:
        """收拾被杀掉的写入与遗忘留在媒体库里的原图（MediaStore.recover，第七轮体检）：标记点名、
        这个数据库里没有记录引用的原图删掉。cuemem serve 与 cuemem proxy 启动时与之后每小时
        （api.app._sweep_jobs）、cuemem reindex 调用。返回（删掉的，有记录、留着的）张数。"""
        if self.media is None:
            return 0, 0
        deleted, kept = self.media.recover(self.db.media_sha_in_use)
        if deleted:
            logger.info("媒体库：删掉 %d 张没有提交的写入或遗忘留下的原图", deleted)
        return deleted, kept

    def _hand_over(self, space_id: str) -> None:
        """遗忘提交之后还有没做完的巩固（重放抛出了异常，或有会话抽取失败）：有后台线程时交给它，
        按退避补齐。以前要等这个空间的下一次写入或重启。"""
        if self.worker is not None and space_id in self.db.spaces_with_work(
            PIPELINE_VERSION, MAX_ATTEMPTS
        ):
            self.worker.submit(space_id)

    def _forget_targets(
        self,
        space_id: str,
        session_ids: Sequence[str],
        turn_ids: Sequence[str],
        follow_citations: bool,
        restated_turn_ids: Sequence[str],
    ) -> tuple[list[Turn], int]:
        """要删的发言（按日志顺序）与沿引用扩散多出来的条数。遗忘与预览共用。

        只读要删的会话与发言（以前读整个空间的日志）。"""
        asked, sessions = sorted(set(turn_ids)), sorted(set(session_ids))
        wanted_turns = {t.id for t in self.db.turns_of(space_id, ids=asked, session_ids=sessions)}
        cascaded = 0
        if follow_citations and wanted_turns:
            expanded = self._follow_citations(space_id, wanted_turns)
            cascaded = len(expanded - wanted_turns)
            wanted_turns = expanded
        wanted_turns |= set(restated_turn_ids)  # 不在日志里的 ID 下面读不到，与以前相同
        return self.db.get_turns(space_id, ids=sorted(wanted_turns)), cascaded

    def _remove_traces(
        self, space_id: str, texts: Sequence[str], refs: Collection[str] = ()
    ) -> tuple[int, list[str], list[str]]:
        """删除这个空间里的 trace：属性中含有被删原话的（太短的话不作依据，免得误删），以及
        检索记录（spans、events）里有被删记忆 ID 的——回答模型看过它，回答可能复述了它。
        返回删除的条数、这些 trace 里的查询（trace_queries：提问、L2 的子查询与追加的查询、Agent
        自己的检索，它们的查询向量也要清掉；重写不了、整个删掉的 trace 文件里别的 trace 的也在内，
        见 TraceSink.remove）与没能清理的 trace 文件名。

        按 ID 宁多勿漏（D-046、D-051）：检索总会带上前几名候选，空间小的时候，遗忘一段会话
        可能删掉大部分回答的 trace。trace 只是排查用的 JSONL，产品里没有地方读它。"""
        wanted = [t for t in texts if len(t.strip()) >= 12]
        ids = set(refs)
        if self.tracer is None or not (wanted or ids):
            return 0, [], []
        questions: list[str] = []

        def doomed(record: dict[str, Any]) -> bool:
            attrs = record.get("attrs") or {}
            if attrs.get("space") != space_id:
                return False
            blob = " ".join(str(v) for v in attrs.values())
            hit = any(text in blob for text in wanted)
            if not hit and ids:
                hit = not ids.isdisjoint(_strings([record.get("spans"), record.get("events")]))
            if hit:
                questions.extend(trace_queries(record))
            return hit

        dropped: list[str] = []
        left: list[str] = []
        needle = _space_needle(space_id)
        removed = self.tracer.remove(doomed, contains=needle, dropped=dropped, left=left)
        return removed, [*questions, *_text_only(dropped)], left

    def _follow_citations(self, space_id: str, turns: set[str]) -> set[str]:
        """沿引用扩散：要删的发言所在的轮、由它们抽取的事实、其中的图片，凡是被后来的回复
        引用过，那一轮也要删；新删的轮又可能被更后来的回复引用，直到没有新的为止。

        "轮"只读用到的发言所在的会话（一轮的发言都在这一轮的会话里），读过的会话记下来，不再
        读整个空间的"轮"。事实与图片照旧整个读（没有派生记忆时什么都没有）。"""
        round_of: dict[str, MemoryUnit] = {}
        loaded: set[str] = set()

        def load(turn_ids: Collection[str]) -> None:
            found = self.db.get_turns(space_id, ids=sorted(turn_ids)) if turn_ids else []
            fresh = sorted({t.session_id for t in found} - loaded)
            for unit in self.db.list_units(space_id, kinds=["round"], session_ids=fresh):
                for turn_id in unit.source_turn_ids:
                    round_of[turn_id] = unit
            loaded.update(fresh)

        facts = self.db.get_facts(space_id)
        media = self.db.get_media(space_id)
        doomed = set(turns)
        frontier = set(turns)
        while frontier:
            load(frontier)
            items = {round_of[t].id for t in frontier if t in round_of}
            items |= {f.id for f in facts if frontier & set(f.source_turn_ids)}
            items |= {m.id for m in media if m.source_turn_id in frontier}
            citing = set(self.db.citing_turns(space_id, sorted(items))) - doomed
            load(citing)
            fresh: set[str] = set()
            for turn_id in citing:  # 整轮删除：用户的问话里也可能带着同样的信息
                unit = round_of.get(turn_id)
                fresh |= set(unit.source_turn_ids) if unit is not None else {turn_id}
            frontier = fresh - doomed
            doomed |= frontier
        return doomed

    def restating_turns(
        self,
        space_id: str,
        statements: Sequence[str],
        *,
        exclude: Collection[str] = (),
        limit: int = 8,
        floor: float = 0.2,
    ) -> list[str]:
        """原始日志里还有哪些发言复述了被删的信息（N10，D-051），返回这些发言的 ID。

        沿引用扩散只追得到引用过它的回复。助手在当时的对话里顺口转述的（"她 10 月 3 日生日，
        早点下单"），或者进行中的会话里问候时提了一句的，都没有引用，删了出处照样留在日志里。
        对每条要删的事实，按向量取最相近的几轮（包括进行中的会话），把其中的发言逐条交给
        便宜的模型，确认哪几条仍在透露它；只是提到同一个人或话题的不算。

        逐条而不是整轮判断：助手顺口转述时，同一轮里用户说的常常是别的事（"我跑鞋换成
        40 码了"），整轮删掉会连带删掉无关的记忆。
        """
        wanted = [s for s in dict.fromkeys(statements) if s.strip()]
        if not wanted:
            return []
        skip = set(exclude)
        found: list[str] = []
        vectors = self.embedder.embed(wanted, "query").dense
        for statement, vector in zip(wanted, vectors, strict=True):
            hits = self.vectors.search_dense(space_id, vector, limit * 2, kinds=["round"])
            ids = [h.unit_id for h in hits if h.score >= floor]
            rounds = [
                u for u in self.db.get_units(space_id, ids) if not skip & set(u.source_turn_ids)
            ]
            rounds = rounds[:limit]
            if not rounds:
                continue
            order = [t for u in rounds for t in u.source_turn_ids]
            by_id = {t.id: t for t in self.db.get_turns(space_id, ids=order)}
            turns = [by_id[t] for t in order if t in by_id]
            listing = "\n\n".join(
                f"[{n}] {t.role.capitalize()}: {t.text[:1500]}" for n, t in enumerate(turns, 1)
            )
            prompt = f'Deleted fact: "{statement}"\n\nConversation excerpts:\n{listing}'
            verdict = self.llm.structured(
                "extractor",
                [
                    {"role": "system", "content": RESTATED_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                RegrownOutput,
                cache_scope=scope(space_id, "forget"),  # 遗忘时删掉（见 forget、forget_memories）
            ).value
            for n in verdict.same:
                if 1 <= n <= len(turns):
                    found.append(turns[n - 1].id)
        return list(dict.fromkeys(found))

    def regrown_facts(
        self, space_id: str, statements: Sequence[str], *, threshold: float = 0.55, limit: int = 8
    ) -> list[Fact]:
        """遗忘之后重建出来的事实里，哪些还在说被删的信息（N10）。

        沿引用扩散只追得到引用过它的回复；助手在当时的对话里顺口转述（"她 10 月 3 日生日，
        早点下单"）而没有引用的，删掉出处、重建之后，同样的信息会从这一轮重新抽出来。
        先按向量相似度挑候选（同一个人的其他信息也会进来，开发时实测 0.5–0.57，复述 0.6–0.9），
        再让便宜的模型逐条确认：完整复述、换了说法、只透露一部分都算，只是提到同一个人或话题不算。
        """
        facts = self.db.get_facts(space_id)
        wanted = [s for s in dict.fromkeys(statements) if s.strip()]
        if not facts or not wanted:
            return []
        vectors = self.embedder.embed([*wanted, *(f.statement for f in facts)], "document").dense
        similarity = vectors[: len(wanted)] @ vectors[len(wanted) :].T
        found: dict[str, Fact] = {}
        for row, statement in enumerate(wanted):
            order = [int(i) for i in similarity[row].argsort()[::-1][:limit]]
            candidates = [facts[i] for i in order if similarity[row, i] >= threshold]
            if not candidates:
                continue
            listing = "\n".join(f"{n}. {f.statement}" for n, f in enumerate(candidates, 1))
            verdict = self.llm.structured(
                "extractor",
                [
                    {"role": "system", "content": REGROWN_SYSTEM},
                    {
                        "role": "user",
                        "content": f'Deleted fact: "{statement}"\n\nRemaining facts:\n{listing}',
                    },
                ],
                RegrownOutput,
                cache_scope=scope(space_id, "forget"),
            ).value
            for n in verdict.same:
                if 1 <= n <= len(candidates):
                    found.setdefault(candidates[n - 1].id, candidates[n - 1])
        return list(found.values())

    def round_turns(self, space_id: str, turn_ids: Sequence[str]) -> list[str]:
        """把发言扩展成所在的整轮（用户的话 + 助手的回复）。遗忘一条事实或一张图时要删整轮：
        助手在同一轮的回复里往往复述了同样的信息（"Ana 十月三号生日快乐"），只删用户那句，
        之后照样检索得到。"""
        wanted = set(turn_ids)
        out = list(dict.fromkeys(turn_ids))
        if not wanted:  # 只删会话或发言时（以前照样读一遍整个空间的"轮"）
            return out
        # 只读这些发言所在的会话的"轮"（一轮的发言都在这一轮的会话里）
        sessions = {t.session_id for t in self.db.get_turns(space_id, ids=sorted(wanted))}
        for unit in self.db.list_units(space_id, kinds=["round"], session_ids=sorted(sessions)):
            if wanted & set(unit.source_turn_ids):
                out.extend(t for t in unit.source_turn_ids if t not in out)
        return out

    def forget_memories(
        self,
        space_id: str,
        *,
        session_ids: Sequence[str] = (),
        turn_ids: Sequence[str] = (),
        fact_ids: Sequence[str] = (),
        media_ids: Sequence[str] = (),
        report_rebuild_errors: bool = False,
    ) -> ForgetReport:
        """按记忆遗忘：会话、发言、事实或图片（服务层、SDK 与 MCP 共用，N12 从服务层移来）。

        原始日志是唯一的事实来源：删一条事实或一张图，删的是它出自的那一轮对话（用户的话与助手
        的回复），然后由剩下的日志重建所有派生记忆（D-021）。删事实时还要追没有引用、追不到的
        转述（D-051）：先在原始日志里找复述了它的发言（包括进行中的会话）一起删；重建之后如果
        同样的信息又从别处长了出来，再删它的出处，最多再追 REGROW_ROUNDS 轮。按内容找到的转述
        只删那条发言、不沿引用扩散：同一轮里用户说的别的事，以及后来引用这些事的回复，都不该连带删掉。

        report_rebuild_errors：删除做完之后重建或检查转述出错时不抛出，写在报告的 rebuild_error
        里（见 forget），不再往下追转述（与抛出时相同）。删除之前出错（找转述时）照常抛出：什么都
        没删。

        trace：一次调用写一行 forget（找转述是 restated 阶段，每次兜底检查一个 regrown 阶段，
        每一轮删除一个 forget 阶段），耗时从等巩固锁之前算起；preview_forget 不写 trace。
        """
        # 一次调用一条 forget 的 trace（第十轮体检 Q12）：找转述与兜底检查的模型调用以前在 trace
        # 之外（只有账本记着），每一轮 forget 又各写一行。里面的 forget 成了它的一个阶段，属性
        # 最后照合并的报告写（不然后一轮盖掉前一轮的 sessions）
        with start_trace("forget", self.tracer, space=space_id) as trace:
            with span("restated"):
                turns, restated, statements = self._forget_plan(
                    space_id, turn_ids, fact_ids, media_ids
                )
            try:
                report = self.forget(
                    space_id,
                    session_ids=list(session_ids),
                    turn_ids=list(dict.fromkeys(turns)),
                    restated_turn_ids=restated,
                    report_rebuild_errors=report_rebuild_errors,
                )
                report = replace(report, restated=len(restated))
                for _ in range(REGROW_ROUNDS if statements and not report.rebuild_error else 0):
                    try:
                        with span("regrown"):
                            regrown = self.regrown_facts(space_id, statements)
                    except Exception as exc:
                        if not report_rebuild_errors:
                            raise
                        report = replace(report, rebuild_error=_error_text(exc))
                        break
                    if not regrown:
                        break
                    more = [t for f in regrown for t in f.source_turn_ids]  # 同样只删出处那条发言
                    again = self.forget(
                        space_id,
                        restated_turn_ids=more,
                        report_rebuild_errors=report_rebuild_errors,
                    )
                    report = report.merged(replace(again, regrown=len(regrown)))
                    if report.rebuild_error:
                        break
            finally:
                # 找转述与兜底时为被删的陈述算过查询与文档两种向量，兜底那次还在 forget 清理之后：
                # 一并删掉（中途失败时也删）。兜底的请求里有被删的陈述，最后一次没有 forget 跟在后面
                # 替它清理，它的缓存条目（归属 forget）也在这里删
                purged = llm_purged = 0
                if statements and isinstance(self.embedder, CachedEmbedder):
                    purged = self.embedder.purge(statements, "query") + self.embedder.purge(
                        statements
                    )
                if statements and self.llm.cache is not None:
                    llm_purged = self.llm.cache.delete_scope(scope(space_id, "forget"))
            trace.attrs.update(
                turns_deleted=report.turns_deleted,
                sessions=report.sessions_affected,
                cascaded=report.cascaded,
                restated=report.restated,
                regrown=report.regrown,
            )
        return replace(
            report,
            embed_cache_purged=report.embed_cache_purged + purged,
            llm_cache_purged=report.llm_cache_purged + llm_purged,
        )

    def _forget_plan(
        self,
        space_id: str,
        turn_ids: Sequence[str],
        fact_ids: Sequence[str],
        media_ids: Sequence[str],
    ) -> tuple[list[str], list[str], list[str]]:
        """按记忆遗忘的第一步：（要删的发言，按内容找到的转述，被删事实的陈述）。"""
        sources: list[str] = []
        statements: list[str] = []
        if fact_ids:
            for fact in self.db.get_facts(space_id, ids=list(fact_ids)):
                sources.extend(fact.source_turn_ids)
                statements.append(fact.statement)
        if media_ids:
            items = self.db.get_media(space_id, ids=list(media_ids))
            sources.extend(m.source_turn_id for m in items)
        # 事实与图片出自的发言扩展成整轮：助手的回复里常常复述了同样的信息
        turns = list(dict.fromkeys([*turn_ids, *self.round_turns(space_id, sources)]))
        restated = self.restating_turns(space_id, statements, exclude=turns)
        return turns, restated, statements

    def preview_forget(
        self,
        space_id: str,
        *,
        session_ids: Sequence[str] = (),
        turn_ids: Sequence[str] = (),
        fact_ids: Sequence[str] = (),
        media_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        """遗忘的预演（N12，对标 Supermemory、Redis Agent Memory Server 的 dry_run）：
        会删哪些发言（含沿引用扩散与按内容找到的转述）、哪些事实会随之消失，但什么都不删。

        找转述要调用一次便宜的模型（与真正遗忘时相同，结果进缓存）。重建之后"又长出来"的
        事实（REGROW_ROUNDS）要真的重建才知道，预演里没有；事实一栏只是出处全在被删发言里的那些。
        """
        turns, restated, _ = self._forget_plan(space_id, turn_ids, fact_ids, media_ids)
        targets, cascaded = self._forget_targets(
            space_id, session_ids, turns, follow_citations=True, restated_turn_ids=restated
        )
        doomed = {t.id for t in targets}
        facts = [
            f
            for f in self.db.get_facts(space_id)
            if f.source_turn_ids and set(f.source_turn_ids) <= doomed
        ]
        return {
            "turns": [
                {"id": t.id, "session_id": t.session_id, "role": t.role, "text": t.text}
                for t in targets
            ],
            "sessions_affected": sorted({t.session_id for t in targets}),
            "cascaded": cascaded,
            "restated": len(restated),
            "facts": [{"id": f.id, "memory": f.statement} for f in facts],
            "images": len(self.db.get_media(space_id, turn_ids=sorted(doomed))) if doomed else 0,
        }

    def delete_space(self, space_id: str, *, purge_traces: bool = True) -> ForgetReport:
        """删除整个记忆空间（SDK 的 delete_all，N12）：先按会话遗忘全部日志（连带清理缓存、
        trace 与没有别处引用的原图），再删掉空间本身的记录与向量集合，以及元信息里写着它的 ID
        的（各会话的 next_idx、巩固配置的指纹、崩溃时留下的进行中会话的标记；本进程里还在进行中
        的会话的标记留着，否则进程崩溃时它之后写的发言没人接手）。

        purge_traces：再删掉这个空间的全部 trace（purge_space_traces）。遗忘只删看过被删内容的，
        留下的（例如没有列出记忆 ID 的 L0 检索）里还有用户问过的话。一次删很多空间时（reset）传
        False，删完之后一起调用 purge_space_traces，不为每个空间把 trace 文件读一遍。

        两步都在巩固锁里：并发写入登记的巩固不会落在遗忘与删除之间。读写门与遗忘一样在巩固锁
        之后拿（见 _exclusive），里面的遗忘重入两把锁。不能在这个空间的 reading 里调用。
        空间的读写门与巩固锁本身不删：已经在等旧的门的读取会与拿到新的门的遗忘同时进去。"""
        with self._exclusive(space_id):
            report = self.forget(space_id, session_ids=sorted(self.db.get_sessions(space_id)))
            self.vectors.delete_space(space_id)  # 先于数据库：旧名字的集合按库里的记忆单元核对归属
            self.db.delete_space(space_id)
            # Claude 记忆工具在这个空间里的一切（没有笔记的文件、spaces 里的那一行也在内）
            self._prune_claude_store(space_id, None, None)
            self._bump_forget_epoch(space_id)  # 画像等派生记忆也没了（空间里没有会话时遗忘不加）
            prefix = _open_mark(space_id)
            with self._open_lock:  # 与 open_session 的顺序相同：先这把锁、后数据库
                live = {sid for space, sid in self._open if space == space_id}
                for key in self.db.meta_keys(prefix):
                    if key.removeprefix(prefix) not in live:
                        self.db.delete_meta(key)
                # 接手过的、留着待接手的也忘掉：之后同名的 add 是一个普通的会话，不重新打开
                self._handed_over = {k: v for k, v in self._handed_over.items() if k[0] != space_id}
                self._deferred = {k for k in self._deferred if k[0] != space_id}
            if purge_traces:  # 在遗忘之后：遗忘自己的 trace 也删掉
                self.purge_space_traces([space_id])
            if self.worker is not None:  # 遗忘里删过一遍；期间后台线程又记下的也删
                self.worker.drop(space_id)
            self.db.scrub()
        return report

    def purge_space_traces(self, space_ids: Collection[str]) -> int:
        """删掉这些空间的全部 trace（删除空间之后），连同其中查询（trace_queries）的查询向量。
        返回删除的条数。"""
        wanted = set(space_ids)
        if self.tracer is None or not wanted:
            return 0
        questions: list[str] = []

        def gone(record: dict[str, Any]) -> bool:
            attrs = record.get("attrs") or {}
            space = attrs.get("space")
            if not isinstance(space, str) or space not in wanted:
                return False
            questions.extend(trace_queries(record))
            return True

        # 一个空间（delete_all）时先按空间 ID 筛；reset 删的是全部空间，筛不掉几行
        only = next(iter(wanted)) if len(wanted) == 1 else None
        needle = None if only is None else _space_needle(only)
        dropped: list[str] = []  # 重写不了、整个删掉的文件里别的 trace 的提问（TraceSink.remove）
        removed = self.tracer.remove(gone, contains=needle, dropped=dropped)
        questions += _text_only(dropped)
        if questions:
            # trace 已经删了：这里抛出的话，重试（delete_all、reset）找不到这些提问。与遗忘的
            # 第 6 步一样记警告、不抛出（第四轮复审）
            try:
                self._purge_queries(questions)
            except Exception:
                logger.warning(
                    "删除空间的 trace 之后，提问的查询向量没能清理（%d 条）",
                    len(questions),
                    exc_info=True,
                )
        return removed

    def _purge_queries(self, texts: Sequence[str]) -> int:
        """删掉这些文字的查询向量，返回删掉的条数：文本向量器的，以及以文搜图时图片向量器算的
        （有图的空间里 L1 把提问、L2 的子查询与追加的查询都另算一个图片空间里的文字向量，与文本
        向量在同一个缓存文件里）。以前只删文本向量器的（D-070 留待以后的第 6 项）。"""
        purged = 0
        if isinstance(self.embedder, CachedEmbedder):
            purged += self.embedder.purge(texts, "query")
        if isinstance(self.image_embedder, DashScopeMultimodalEmbedder):
            purged += self.image_embedder.purge(texts)
        return purged

    def prune_traces(self, days: int, *, today: date | None = None) -> tuple[int, int]:
        """删掉 days 天之前的 trace 文件（traces_retention_days，见 expire_traces），连同其中查询
        （trace_queries）的查询向量（见 _purge_queries）。返回删掉的文件数与查询向量数。

        查询向量跟着 trace 一起删：遗忘只能从 trace 里找到问过被删内容的提问（见 _remove_traces），
        trace 过期了、查询向量还在的话，之后遗忘就清不掉它。带图的提问另外按去掉图片标记的文字删
        （记忆代理拿消息里的文字部分做检索查询，见 forget）。评测共用向量缓存：服务的用户问过与
        评测逐字相同的问题时，评测的那条查询向量也删了，重放时要重新算（遗忘本来也是这样）。
        LLM 缓存不动：回答的条目与评测的分不开（同样按空间的 ask 归属），源码仓库里又是同一个
        文件，按时间删会删掉评测的回答。"""
        if self.tracer is None:
            return 0, 0
        files, questions = self.tracer.prune((today or date.today()) - timedelta(days=days))
        purged = self._purge_queries(_text_only(questions)) if questions else 0
        return files, purged

    def expire_traces(self, *, today: date | None = None) -> tuple[int, int]:
        """按配置的 traces_retention_days 删过期的 trace（prune_traces）：cuemem serve 与 cuemem
        proxy 启动时与之后每分钟调用一次（见 api.app._sweep），每天只在第一次真的去删。没设时什么
        都不做。以前 trace 一直留着：每次请求都写一两行，遗忘要把全部用户的 trace 读一遍。"""
        days = self.settings.traces_retention_days
        today = today or date.today()
        if days is None or self._traces_expired == today:
            return 0, 0
        files, purged = self.prune_traces(days, today=today)
        self._traces_expired = today  # 出错时下一分钟再试
        if files:
            logger.info(
                "删掉了 %d 个 %d 天之前的 trace 文件，清掉 %d 个查询向量", files, days, purged
            )
        return files, purged

    def purge_expired(
        self,
        space_id: str | None = None,
        *,
        older_than: timedelta,
        now: datetime | None = None,
    ) -> dict[str, ForgetReport]:
        """真的删掉过期了 older_than 以上的发言（SDK 的 expiration_date）：按空间各遗忘一次
        （forget，连同派生的事实、摘要、向量、图片、缓存与 trace，再从剩下的日志重放）。
        space_id 为 None 时是所有有过期时间的空间。返回空间 → 遗忘的报告，没有要删的空间不在里面
        （不重放、不发请求）。

        只删过期的发言本身（follow_citations=False）：后来没给过期时间、引用了它的回复留着，
        同读取时的规则（一条记忆的出处各句都过期了才过期）；同一件事后来又说过一次的，重放时
        从那一句重新抽出来。已经导出的文件不在 CueMem 里，删不到。

        一个空间出错不影响别的空间，都做完之后把第一个出错抛出去（删掉的不会再删一遍）。"""
        cutoff = (now or datetime.now()) - older_than
        spaces = [space_id] if space_id is not None else self.db.spaces_with_expiring()
        reports: dict[str, ForgetReport] = {}
        failed: Exception | None = None
        for space in spaces:
            stamps = self.db.expiring_turns(space)
            doomed = sorted(t for t, stamp in stamps.items() if expiry_instant(stamp) <= cutoff)
            if not doomed:
                continue
            try:
                reports[space] = self.forget(
                    space, turn_ids=doomed, follow_citations=False, report_rebuild_errors=True
                )
            except Exception as exc:
                logger.warning("删空间 %s 里过期的记忆出错", space, exc_info=True)
                failed = failed or exc
        if failed is not None:
            raise failed
        return reports

    def expire_memories(self, *, today: date | None = None) -> dict[str, ForgetReport]:
        """按配置的 expired_retention_days 删过期的记忆（purge_expired）：cuemem serve 与 cuemem
        proxy 启动时与之后每分钟调用一次（见 api.app._sweep），每天只在第一次真的去删。没设时
        什么都不做（默认）：过期的记忆只是读取时不给出，要 delete 才删。每个要删的空间重放一遍
        （巩固的请求大多由 LLM 缓存给出），重放期间这个空间的读写都要等。"""
        days = self.settings.expired_retention_days
        today = today or date.today()
        if days is None or self._memories_expired == today:
            return {}
        reports = self.purge_expired(older_than=timedelta(days=days))
        self._memories_expired = today  # 出错时下一分钟再试（已经删掉的不会再删）
        if reports:
            logger.info(
                "删掉了 %d 个空间里过期 %d 天以上的 %d 条发言",
                len(reports),
                days,
                sum(r.turns_deleted for r in reports.values()),
            )
        return reports

    # ---------- 读取 ----------

    def search(self, space_id: str, query: str, k: int | None = None) -> list[Hit]:
        return self.retriever.search(space_id, query, k or self.settings.retrieval.naive_k)

    def recall(
        self,
        space_id: str,
        query: str,
        *,
        k: int | None = None,
        fact_k: int | None = None,
        fact_keys: bool = True,
        current_only: bool = False,
        chain: bool = True,
    ) -> MemoryView:
        cfg = self.settings.retrieval
        return self.fact_retriever.search(
            space_id,
            query,
            k=k or cfg.naive_k,
            fact_k=fact_k or cfg.fact_k,
            pool=cfg.fact_pool,
            fact_keys=fact_keys,
            current_only=current_only,
            chain=chain,
        )

    def ask(
        self,
        space_id: str,
        question: str,
        *,
        question_time: datetime | None = None,
        k: int | None = None,
        mode: AskMode = "l1",
        validity: Validity = "full",
        show_facts: bool = True,
        profile: bool = True,
        fact_keys: bool = True,
        l1: L1Config | None = None,
        relative_time: bool = True,
        l2: L2Config | None = None,
        notes: bool | None = None,
        router: Router = "learned",
        lam: float | None = None,
        hide_expired: bool = False,
    ) -> Answer:
        """检索并回答。

        - mode="l0"：只用常驻上下文（核心记忆，即用户画像），不检索（§6.1，N7 控制器的动作之一）；
        - mode="l1"（默认）：L1 快速召回——多粒度混合检索、时间感知、时间感知打包（N4）；
        - mode="l2"：L2 深度检索——查询规划、多查询召回、图扩散、充分性检查与补检索（N5）；
        - mode="auto"：检索控制器选档（N7）。router="learned"（默认）：探针特征 → 两段式控制器，
          在 L0 / L1 / L2 与"要不要再看原图"之间按 P̂(答对) − λ·成本选，lam 不填用模型里的默认值；
          "hybrid"：门控拿不准时再问 LLM；"llm"：零样本 LLM 路由；"rule"：规则版（B6r，N5）；
        - mode="agent"：模型自主检索（B3）——reader 带 memory_search 工具自己决定检索；
        - mode="hatch"：控制器先选档召回，再交给带 memory_search 工具的 reader，缺什么自己补查
          （N8 的 Agent 做法，B6a，D-042）；
        - mode="facts"：B2F，dense 检索 + 事实增强键 + 带有效期的事实 + 核心记忆（N3）；
        - mode="naive"：B2 基线，只在"轮"上做 dense 检索。
        notes：reader 先记笔记再回答（并按检索计划给阅读提示）；默认 L2 开、L1 关。
        还没巩固过的空间，l1 与 facts 模式也能用（只是没有事实可用）。
        question_time 带时区时换算成本机时间（与存下来的时间一致，见 core/timeutil.py）。
        hide_expired：不用已经过期的记忆（见 retrieve；agent 与 hatch 的 memory_search 也不给），
        SDK 的 answer 打开它；facts 与 naive 两种评测的基线不看它。
        """
        when = naive_local(question_time) if question_time is not None else datetime.now()
        cache_scope = scope(space_id, "ask")
        with (
            self.reading(space_id),  # 遗忘等这次回答写完缓存与 trace
            start_trace("ask", self.tracer, space=space_id, question=question, mode=mode) as trace,
        ):
            recall: Recall | None = None
            if mode in ("l0", "l1", "l2", "auto"):
                recall = self.retrieve(
                    space_id,
                    question,
                    question_time=when,
                    mode=mode,
                    router=router,
                    lam=lam,
                    k=k,
                    l1=l1,
                    l2=l2,
                    cache_scope=cache_scope,
                    hide_expired=hide_expired,
                )
            if recall is not None and recall.level == "l0":
                answer = self.reader.answer_with_memory(
                    question, recall.view, question_time=when, cache_scope=cache_scope
                )
            elif recall is not None and recall.level == "l1":
                use_l1_notes = self.settings.retrieval.l1_notes if notes is None else notes
                if use_l1_notes:  # 笔记式阅读用规则版计划给阅读提示（不调用规划模型）
                    answer = self.reader.answer_deep(
                        question,
                        recall.view,
                        plan=rule_plan(question, when),
                        question_time=when,
                        cache_scope=cache_scope,
                    )
                else:
                    answer = self.reader.answer_with_memory(
                        question,
                        recall.view,
                        question_time=when,
                        show_facts=show_facts,
                        profile=profile,
                        relative_time=relative_time,
                        cache_scope=cache_scope,
                    )
            elif recall is not None:  # L2
                assert recall.plan is not None
                if notes is None or notes:
                    answer = self.reader.answer_deep(
                        question,
                        recall.view,
                        plan=recall.plan,
                        question_time=when,
                        cache_scope=cache_scope,
                    )
                else:
                    answer = self.reader.answer_with_memory(
                        question,
                        recall.view,
                        question_time=when,
                        relative_time=True,
                        cache_scope=cache_scope,
                    )
                answer.details = dict(recall.details)
            elif mode in ("agent", "hatch"):
                if mode == "hatch":  # 控制器先选档召回，模型可以再用 memory_search 补查（B6a）
                    recall = self.retrieve(
                        space_id,
                        question,
                        question_time=when,
                        mode="auto",
                        router=router,
                        lam=lam,
                        k=k,
                        l1=l1,
                        l2=l2,
                        cache_scope=cache_scope,
                        hide_expired=hide_expired,
                    )
                now = datetime.now()
                gone = self.expired_ids(space_id, now) if hide_expired else frozenset()
                core = self.db.get_core_memory(space_id)
                if gone:  # 画像与 memory_search 同样不给过期的记忆
                    core = self.visible_core(space_id, core, now)
                _record_profile(core)

                def search(query: str, cfg: L1Config) -> L1Result:
                    if not gone:
                        return self.l1.search(space_id, query, when, cfg)
                    found = self.l1.search(space_id, query, when, cfg, hidden=gone)
                    media = {mid: m for mid, m in found.media.items() if mid not in gone}
                    return replace(
                        found,
                        rounds=[h for h in found.rounds if h.unit.id not in gone],
                        facts=[fh for fh in found.facts if fh.fact.id not in gone],
                        media=media,
                        attach=[mid for mid in found.attach if mid in media],
                    )

                answer = self.agent.answer(
                    question,
                    question_time=when,
                    search=search,
                    core=core,
                    cache_scope=cache_scope,
                    recalled=recall.view if recall is not None else None,
                )
            elif mode == "naive":
                hits = self.search(space_id, question, k)
                answer = self.reader.answer(
                    question, hits, question_time=when, cache_scope=cache_scope
                )
            else:
                view = self.recall(
                    space_id,
                    question,
                    k=k,
                    fact_keys=fact_keys,
                    current_only=validity == "current",
                    chain=validity == "full",
                )
                if profile:
                    _record_profile(view.core)
                answer = self.reader.answer_with_memory(
                    question,
                    view,
                    question_time=when,
                    validity=validity,
                    show_facts=show_facts,
                    profile=profile,
                    cache_scope=cache_scope,
                )
            if recall is not None and recall.decision is not None:
                answer.details["route"] = route_details(recall)
            if recall is not None and recall.level != "l0" and recall.view.attach:
                answer.details["attached"] = list(recall.view.attach)  # 附了原图的图片（再感知）
            trace.attrs.update(answer=answer.answer, citations=answer.citations)
        return answer

    def retrieval_trace(
        self, space_id: str, question: str, mode: str
    ) -> AbstractContextManager[object]:
        """retrieve 自己的那条 trace（见 retrieve）：已经在某个 trace 里时什么也不做，否则开一条
        retrieve（属性是空间、提问的原文与 mode：遗忘按它们找到这条 trace 与提问的查询向量）。

        把 L0 改走 L1 的调用方（SDK 的 search、context_evidence、recall_listing）在 reading 里
        用它包住两次 retrieve，一共只写一行（第十轮体检 Q22；以前两次各写一行，提问的原文存了
        两遍，第二行的 mode 是 l1）。不要在调用方直接 start_trace：在别的 trace 里那样会多出一个
        带着提问原文的 retrieve 阶段。"""
        if current_trace() is not None:
            return nullcontext()
        return start_trace("retrieve", self.tracer, space=space_id, question=question, mode=mode)

    def retrieve(
        self,
        space_id: str,
        question: str,
        *,
        question_time: datetime | None = None,
        mode: RecallMode = "auto",
        router: Router = "learned",
        lam: float | None = None,
        k: int | None = None,
        l1: L1Config | None = None,
        l2: L2Config | None = None,
        exclude: Collection[str] = (),
        cache_scope: str | None = None,
        candidates: L1Candidates | None = None,
        hide_expired: bool = False,
        expired: frozenset[str] | None = None,
    ) -> Recall:
        """只检索、不回答：按 mode 取记忆（auto 由检索控制器选档），返回交给回答模型的材料。

        ask() 与 Agent（N8）共用这一步。exclude 是已经在上下文里的轮与图片的 ID
        （Agent 的工作记忆），不参与探针与检索。

        探针打过分的候选不丢：控制器选 L1 时直接打包；选 L2 时原问题的召回用探针的结果（见
        L2Retriever.search）；返回的 Recall 带着它们，调用方把 L0 改走 L1 时（recall_listing 的
        at_least_l1）以 mode="l1" 与 candidates 传回来、直接打包，不再检索一遍。candidates 必须
        是同一个问题、同一个问题时间、同样的 exclude、同样的过期记忆与 L1 配置下的探针结果，
        调用方还要在两次检索期间一直持有这个空间的读（with reading(space_id)）：候选是探针取到
        内存里的轮与事实，两次之间插进来的遗忘删掉了它们，打包出来的却还是它们。没有持有读时
        不用 candidates、重新检索（R5 之前的做法，结果相同，只是多检索一遍）。

        不在 trace 里时（SDK 的 search、记忆代理、各框架集成与 MCP 的 recall）自己记一条
        retrieve trace（retrieval_trace；把 L0 改走 L1 的调用方用它包住两次检索，只写一行）：
        提问常常就是用户的原话，遗忘时按检索记录找到它、清掉它的查询向量（见
        _remove_traces）。trace 里是提问的全文，没设 traces_retention_days 时一直留着。ask、Agent
        与评测在自己的 trace 里调用，不另记，trace 与用量统计不变。遗忘等进行中的检索写完 trace
        （reading）。

        hide_expired：不给出已经过期的记忆（SDK 的 expiration_date，见 expiry.py）。过期的事实、
        对话片段与图片作为 hidden 交给探针与各路检索，在检索里就排除，名额留给别的记忆（第七轮
        体检 P5：以前加进 exclude，各路先取前 pool 条再去掉，过期的照样占着名额）；exclude 本身
        不变（N8 的 Agent 的工作记忆照旧取完再去掉）。画像去掉过期的几行，检索之后再筛一遍
        （版本链带出的旧事实、装入的轮里的图片）。过期按墙上时间算，不按 question_time，同 SDK 的
        search。SDK 的 answer、记忆代理、MCP 与各框架集成打开它；评测、命令行与冻结的方法不打开。
        空间里没有过期的记忆时（评测的空间从不写过期时间）只多查一次 turn_meta，hidden 是空的，
        画像原样不动，请求逐字节不变。返回的 Recall.expired 是这次算出的过期记忆；同一次 reading
        里带着 candidates 再检索一次时把它作为 expired 传回来，不再算一遍。
        """
        tracing = self.retrieval_trace(space_id, question, mode)
        if candidates is not None and not self._gate(space_id).held():
            candidates = None  # 在下面的 reading 里查就晚了：那时总是持有读
        with self.reading(space_id), tracing:
            now = datetime.now()  # 过期按墙上时间算（同 SDK 的 search），不按 question_time
            gone: frozenset[str] = frozenset()
            if hide_expired:
                gone = expired if expired is not None else self.expired_ids(space_id, now)
            recall = self._retrieve(
                space_id,
                question,
                question_time=question_time,
                mode=mode,
                router=router,
                lam=lam,
                k=k,
                l1=l1,
                l2=l2,
                exclude=exclude,
                hidden=gone,
                cache_scope=cache_scope,
                candidates=candidates,
            )
            out = self._without(space_id, recall, gone, now) if gone else recall
            if hide_expired:
                out = replace(out, expired=gone)
            _record_profile(out.view.core)  # 去掉过期的几行之后：记下的是交给模型的画像
            return out

    def retrieve_many(
        self,
        space_id: str,
        questions: Sequence[str],
        *,
        question_time: datetime | None = None,
        mode: RecallMode = "auto",
        router: Router = "learned",
        lam: float | None = None,
        k: int | None = None,
        l1: L1Config | None = None,
        l2: L2Config | None = None,
        exclude: Collection[str] = (),
        cache_scope: str | None = None,
        hide_expired: bool = False,
    ) -> list[Recall]:
        """批量多查询召回（v0.18）：在同一次 `reading(space_id)` 锁内完成，一次性把全部
        不重复查询批量向量化（N 次网络往返降至 1 次），并复用同一次过期记忆集合计算。"""
        if not questions:
            return []
        with self.reading(space_id):
            now = datetime.now()
            gone: frozenset[str] = self.expired_ids(space_id, now) if hide_expired else frozenset()
            precomputed: dict[str, tuple[FloatArray, SparseVector | None]] = {}
            if mode != "l0":
                unique_qs = list(dict.fromkeys(questions))
                batch = self.embedder.embed(unique_qs, "query")
                for i, q in enumerate(unique_qs):
                    sp = batch.sparse[i] if batch.sparse is not None else None
                    precomputed[q] = (batch.dense[i], sp)
            results: list[Recall] = []
            for question in questions:
                dense_vec, sparse_vec = precomputed.get(question, (None, None))
                with self.retrieval_trace(space_id, question, mode):
                    recall = self._retrieve(
                        space_id,
                        question,
                        question_time=question_time,
                        mode=mode,
                        router=router,
                        lam=lam,
                        k=k,
                        l1=l1,
                        l2=l2,
                        exclude=exclude,
                        hidden=gone,
                        cache_scope=cache_scope,
                        candidates=None,
                        dense_vec=dense_vec,
                        sparse_vec=sparse_vec,
                    )
                    out = self._without(space_id, recall, gone, now) if gone else recall
                    if hide_expired:
                        out = replace(out, expired=gone)
                    _record_profile(out.view.core)
                    results.append(out)
            return results

    def _retrieve(
        self,
        space_id: str,
        question: str,
        *,
        question_time: datetime | None,
        mode: RecallMode,
        router: Router,
        lam: float | None,
        k: int | None,
        l1: L1Config | None,
        l2: L2Config | None,
        exclude: Collection[str],
        cache_scope: str | None,
        candidates: L1Candidates | None,
        hidden: frozenset[str] = frozenset(),
        dense_vec: FloatArray | None = None,
        sparse_vec: SparseVector | None = None,
    ) -> Recall:
        """retrieve 的检索本身（调用方已经持有读、记着 trace）。"""
        when = naive_local(question_time) if question_time is not None else datetime.now()
        cache_scope = cache_scope or scope(space_id, "ask")
        level: str = mode
        decision: RouteDecision | None = None
        used: Router | None = None
        probe_features: dict[str, float] | None = None
        if mode != "l1":
            candidates = None
        if mode == "auto":
            decision, candidates, used, probe_features = self._route(
                space_id,
                question,
                when,
                l1 or L1Config(),
                router,
                lam,
                cache_scope,
                exclude,
                hidden,
                dense_vec=dense_vec,
                sparse_vec=sparse_vec,
            )
            level = decision.level.lower()
            if decision.see:  # 再感知：回答时附上最相关的 3 张原图（N6）
                l1 = replace(l1 or L1Config(), attach_images=3)
                base_l2 = l2 or L2Config()
                l2 = replace(base_l2, l1=replace(base_l2.l1, attach_images=3))
        if level == "l0":
            view = MemoryView(rounds=[], facts=[], core=self.db.get_core_memory(space_id))
            return Recall(
                "l0", view, decision, used, candidates=candidates, probe_features=probe_features
            )
        if level == "l1":
            cfg = l1 or L1Config(k=k or self.settings.retrieval.naive_k)
            if candidates is not None:  # 探针已经打过分：直接打包，不重复检索
                result = self.l1.pack(space_id, candidates, cfg)
            else:
                result = self.l1.search(
                    space_id,
                    question,
                    when,
                    cfg,
                    dense_vec=dense_vec,
                    sparse_vec=sparse_vec,
                    exclude=exclude,
                    hidden=hidden,
                )
            view = MemoryView(
                rounds=result.rounds,
                facts=result.facts,
                core=result.core,
                media=result.media,
                image_mode=image_mode(cfg),
                attach=result.attach,
            )
            self._enhance_view(space_id, question, when, view, hidden=hidden)
            return Recall(
                "l1", view, decision, used, candidates=candidates, probe_features=probe_features
            )
        l2_cfg = l2 or L2Config()
        deep = self.l2.search(
            space_id,
            question,
            when,
            l2_cfg,
            cache_scope=cache_scope,
            exclude=exclude,
            hidden=hidden,
            probe=candidates,
            adaptive_followup=self.settings.retrieval.adaptive_l2_followup,
        )
        view = MemoryView(
            rounds=deep.rounds,
            facts=deep.facts,
            core=deep.core,
            media=deep.media,
            image_mode=image_mode(l2_cfg.l1),
            attach=deep.attach,
        )
        self._enhance_view(space_id, question, when, view, hidden=hidden)
        return Recall(
            "l2",
            view,
            decision,
            used,
            plan=deep.plan,
            details=deep.details(),
            candidates=candidates,
            probe_features=probe_features,
        )

    def _enhance_view(
        self,
        space_id: str,
        question: str,
        when: datetime,
        view: MemoryView,
        *,
        hidden: frozenset[str] = frozenset(),
    ) -> None:
        """应用读取侧可选增强（全部默认关闭，不影响冻结评测结果）：

        1. `deduplicate_excerpts`（v0.13）：合并跨会话精确/近重复召回片段并清理孤立图片；
        2. `annotate_conflicts`（v0.14）：检测未对账单值/正反极性当前事实冲突并标注；
        3. `recency_half_life_days`（v0.14）：非历史/非指定时间区间查询的指数时间新近性温和重排；
        4. `mmr_lambda`（v0.17）：基于 MMR 的跨会话多样性重排，避免同质片段挤占预算；
        5. `aggregation_rollup`（v0.12）：聚合计数/求和/列举题附带全空间去重结构化账本；
        6. `adaptive_high_res`（v0.12）：视觉细节/读字/计数题将 Top-1 附图提至高分辨率。
        """
        ret = self.settings.retrieval
        needs_query = (
            ret.aggregation_rollup
            or ret.adaptive_high_res
            or ret.recency_half_life_days is not None
        )
        if (
            not ret.deduplicate_excerpts
            and not ret.annotate_conflicts
            and ret.mmr_lambda is None
            and not needs_query
        ):
            return
        if ret.deduplicate_excerpts and len(view.rounds) > 1:
            deduped, removed = deduplicate_hits(view.rounds)
            if removed > 0:
                view.rounds = deduped
                kept_media = {m for hit in deduped for m in hit.unit.meta.get("media_ids", [])}
                if view.media:
                    view.media = {k: v for k, v in view.media.items() if k in kept_media}
                if view.attach:
                    view.attach = [m for m in view.attach if m in kept_media]
        if ret.annotate_conflicts and view.facts:
            view.conflicts = detect_fact_conflicts(view.facts)
        if needs_query:
            q = analyze_query(question, when)
            if (
                ret.recency_half_life_days is not None
                and len(view.rounds) > 1
                and q.time_range is None
                and not q.wants_first
                and not q.wants_history
            ):
                view.rounds = apply_recency_decay(view.rounds, when, ret.recency_half_life_days)
            if ret.aggregation_rollup and q.aggregation:
                view.rollup = self._rollup_index(space_id).query(
                    q, seed_facts=view.facts, hidden=hidden
                )
            if ret.adaptive_high_res and q.visual_detail and view.attach:
                view.high_res_top1 = True
                view.high_res_max_side = ret.high_res_visual_side
        if ret.mmr_lambda is not None and len(view.rounds) > 2:
            view.rounds = mmr_rerank_hits(view.rounds, lambda_mult=ret.mmr_lambda)

    def entity_timeline(
        self,
        space_id: str,
        entity: str,
        *,
        since: date | datetime | str | None = None,
        until: date | datetime | str | None = None,
        include_superseded: bool = True,
        hide_expired: bool = True,
        at: datetime | None = None,
    ) -> EntityTimeline:
        """重建指定实体的双时间轴演进视图（零 LLM 调用，自动避开过期事实）。"""
        now = naive_local(at) if at is not None else datetime.now()
        with self.reading(space_id):
            hidden = self.expired_ids(space_id, now) if hide_expired else frozenset()
            return build_entity_timeline(
                self.db,
                space_id,
                entity,
                since=since,
                until=until,
                include_superseded=include_superseded,
                hidden_ids=hidden,
            )

    def audit_space(self, space_id: str, *, at: datetime | None = None) -> SpaceAuditReport:
        """对指定记忆空间执行一次轻量零 LLM 健康与一致性审计。"""
        now = naive_local(at) if at is not None else datetime.now()
        with self.reading(space_id):
            return audit_space_health(self.db, space_id, now=now)

    def related_entities(
        self,
        space_id: str,
        entity: str,
        *,
        max_hops: int = 1,
        current_only: bool = False,
        limit: int = 20,
        hide_expired: bool = True,
        at: datetime | None = None,
    ) -> EntityNeighborhood:
        """探索指定实体的 1-hop / 2-hop 关系邻域（v0.18，零 LLM 调用，自动避开过期事实）。"""
        now = naive_local(at) if at is not None else datetime.now()
        with self.reading(space_id):
            hidden = self.expired_ids(space_id, now) if hide_expired else frozenset()
            return explore_entity_relations(
                self.db,
                space_id,
                entity,
                max_hops=max_hops,
                current_only=current_only,
                limit=limit,
                hidden_ids=hidden,
            )

    def structured_profile(
        self,
        space_id: str,
        *,
        max_chars: int = 2400,
        min_importance: int = 3,
        include_dates: bool = True,
        people_only: bool = False,
        hide_expired: bool = True,
        at: datetime | None = None,
    ) -> StructuredProfile:
        """构建按语义类别分组的结构化用户画像（v0.18，零 LLM 调用，自动避开过期事实）。"""
        now = naive_local(at) if at is not None else datetime.now()
        with self.reading(space_id):
            hidden = self.expired_ids(space_id, now) if hide_expired else frozenset()
            facts = self.db.get_facts(space_id, current_only=True)
            people = (
                [e for e in self.db.get_entities(space_id) if e.type == "person"]
                if people_only
                else ()
            )
            return build_structured_profile(
                space_id,
                facts,
                people,
                max_chars=max_chars,
                min_importance=min_importance,
                include_dates=include_dates,
                hidden_ids=hidden,
                now=now,
            )

    def _rollup_index(self, space_id: str) -> RollupIndex:
        """获取空间的结构化聚合倒排索引，按 `derived_version` O(1) 复用，上限 64 个空间。"""
        version = self.db.derived_version(space_id)
        cached = self._rollup_cache.get(space_id)
        if cached is not None and cached[0] == version:
            self._rollup_cache.move_to_end(space_id)
            return cached[1]
        index = RollupIndex(self.db.get_facts(space_id))
        self._rollup_cache[space_id] = (version, index)
        self._rollup_cache.move_to_end(space_id)
        while len(self._rollup_cache) > 64:
            self._rollup_cache.popitem(last=False)
        return index

    def expired_ids(self, space_id: str, now: datetime) -> frozenset[str]:
        """已经过期的检索单元、事实与图片的 ID（见 expiry.expired_ids）。"""
        return expired_ids(self.db, space_id, now)

    def visible_core(
        self, space_id: str, core: CoreMemory | None, now: datetime
    ) -> CoreMemory | None:
        """画像去掉过期的事实（SDK 的 profile() 也用它）；没有过期的时原样返回。"""
        return visible_core(self.db, space_id, core, now)

    def _without(
        self, space_id: str, recall: Recall, gone: frozenset[str], now: datetime
    ) -> Recall:
        """检索结果再去掉过期的：hidden 挡住了各路检索，版本链补上的旧事实与装入的轮里的图片
        不经过它。"""
        view = recall.view
        media = {mid: m for mid, m in view.media.items() if mid not in gone}
        rollup = view.rollup
        if rollup is not None:
            kept_entries = tuple(e for e in rollup.entries if e.fact.id not in gone)
            rollup = replace(rollup, entries=kept_entries) if kept_entries else None
        kept_facts = [fh for fh in view.facts if fh.fact.id not in gone]
        conflicts = detect_fact_conflicts(kept_facts) if view.conflicts else []
        view = replace(
            view,
            rounds=[h for h in view.rounds if h.unit.id not in gone],
            facts=kept_facts,
            core=self.visible_core(space_id, view.core, now),
            media=media,
            attach=[mid for mid in view.attach if mid in media],
            rollup=rollup,
            conflicts=conflicts,
        )
        return replace(recall, view=view)

    def _route(
        self,
        space_id: str,
        question: str,
        when: datetime,
        cfg: L1Config,
        router: Router,
        lam: float | None,
        cache_scope: str,
        exclude: Collection[str] = (),
        hidden: frozenset[str] = frozenset(),
        *,
        dense_vec: FloatArray | None = None,
        sparse_vec: SparseVector | None = None,
    ) -> tuple[RouteDecision, L1Candidates | None, Router, dict[str, float] | None]:
        """检索控制器选档；学到的控制器先跑探针，选了 L1 时把探针的候选交回去直接打包。

        返回（决定，探针的候选，实际用的控制器，探针特征）：没有模型文件时学到的控制器退回规则版。
        """
        if router == "llm":
            return self.router.decide(question, cache_scope=cache_scope), None, "llm", None
        if router == "rule" or self.learned is None:
            return self.controller.decide(question, when), None, "rule", None
        probe = self.probe.run(
            space_id,
            question,
            when,
            cfg,
            dense_vec=dense_vec,
            sparse_vec=sparse_vec,
            exclude=exclude,
            hidden=hidden,
        )
        has_images = probe.features.get("m_media", 0.0) > 0
        p_none: float | None = None
        asked = False
        if router == "hybrid":
            gate = self.learned.gate(probe.features)
            if HYBRID_BAND[0] < gate < HYBRID_BAND[1]:  # 门控拿不准：问一次 LLM
                asked = True
                llm = self.router.decide(question, cache_scope=cache_scope)
                p_none = HYBRID_CONFIDENCE if llm.level == "L0" else 1 - HYBRID_CONFIDENCE
        decision = self.learned.decide(
            probe.features, has_images=has_images, lam=lam, p_none=p_none
        )
        scores = {**decision.scores, "probe_ms": round(probe.ms, 1)}
        if asked:
            scores["asked_llm"] = 1.0
        return replace(decision, scores=scores), probe.candidates, router, probe.features

    def record_implicit_feedback(
        self,
        recall: Recall,
        *,
        needed_memory: bool,
        weight: float = 1.0,
        fallback_triggered: bool = False,
    ) -> float | None:
        """把线上隐式反馈（如 L0 后模型主动调用 memory_search）喂给在线 Bandit 门控校准器。"""
        if (
            self.calibrator is None
            or self.learned is None
            or self.learned.model.gate_coef is None
            or recall.probe_features is None
        ):
            return None
        z, base_logit = self.learned.model.gate_logit(recall.probe_features)
        updated = self.calibrator.update(
            z,
            base_logit,
            needed_memory=needed_memory,
            weight=weight,
            from_l0=recall.level == "l0",
            fallback_triggered=fallback_triggered,
        )
        if self._bandit_path is not None:
            try:
                self.calibrator.save(self._bandit_path)
            except OSError as exc:
                logger.warning("Failed to save bandit state to %s: %s", self._bandit_path, exc)
        return updated

    def calibration_stats(self) -> dict[str, Any] | None:
        """返回在线 Bandit 门控校准器的实时统计摘要；未启用在线校准时返回 None。"""
        if self.calibrator is None:
            return None
        stats = self.calibrator.stats()
        stats["state_path"] = str(self._bandit_path) if self._bandit_path is not None else None
        return stats

    def search_by_image(
        self, space_id: str, image: Path, k: int = 5
    ) -> list[tuple[MediaItem, float]]:
        """以图搜图（N6）："我之前给你看过这个吗？"——返回最相似的图片记录与余弦相似度。"""
        if self.image_embedder is None:
            return []
        vector = self.image_embedder.embed_images([image])[0]
        hits = self.vectors.search_images(space_id, vector, k)
        items = {m.id: m for m in self.db.get_media(space_id, ids=[h.unit_id for h in hits])}
        return [(items[h.unit_id], h.score) for h in hits if h.unit_id in items]

    # ---------- 检查（记忆检查器 CLI 与之后的界面用） ----------

    def facts(
        self,
        space_id: str,
        *,
        current_only: bool = False,
        valid_at: str | date | None = None,
        known_at: datetime | None = None,
    ) -> list[Fact]:
        """valid_at：YYYY、YYYY-MM、YYYY-MM-DD（或 date）；一年、一个月指这段时间里任何时候成立
        过的事实。别的写法 ValueError（SDK、/api/v1 的 400、CLI 都经过这里）。"""
        period = valid_period(valid_at) if valid_at is not None else None
        if known_at is not None:  # 数据库里按字符串比较：带时区的先换算成本机时间
            known_at = naive_local(known_at)
        return self.db.get_facts(
            space_id, current_only=current_only, valid_period=period, known_at=known_at
        )

    def entities(self, space_id: str) -> list[Entity]:
        return self.db.get_entities(space_id)

    def core_memory(self, space_id: str) -> CoreMemory | None:
        return self.db.get_core_memory(space_id)

    def close(self) -> None:
        if self.worker is not None:
            self.worker.stop()
        self.vectors.close()
        self.db.close()
        if self._owns_caches:  # 关掉最后一个连接时，SQLite 把 WAL 写回并删掉
            if self.llm.cache is not None:
                self.llm.cache.close()
            text_cache = None
            if isinstance(self.embedder, CachedEmbedder):
                text_cache = self.embedder.cache
                text_cache.close()
            image = self.image_embedder
            # 与文本向量同一个文件的另一个连接（from_settings 让两者共用一个，已经关了）
            if (
                isinstance(image, DashScopeMultimodalEmbedder)
                and image.cache is not None
                and image.cache is not text_cache
            ):
                image.cache.close()
        if self._owns_ledger:
            self.ledger.close()
        lock, self._db_lock = self._db_lock, None
        unlock_database(lock)  # 最后放：之后另一个进程才能打开这个数据库

    def __enter__(self) -> MemorySystem:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
