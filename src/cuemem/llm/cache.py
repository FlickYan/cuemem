"""本地 LLM 响应缓存（SQLite）。

供应商、模型、消息、参数完全相同的请求只调用一次 API：既省钱，也让评测结果可以复现。
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import uuid
from collections import OrderedDict
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from cuemem.store.files import spare_write

logger = logging.getLogger(__name__)
_MEM_CACHE_MAX = 2048  # 单进程内存 L1 响应缓存上限，避免重复 SQLite 查询与 JSON 解析


def _clone_json(obj: Any) -> Any:
    """浅层/嵌套 JSON 对象的轻量隔离拷贝，防止调用方修改污染内存 L1 缓存。"""
    if isinstance(obj, dict):
        return {k: _clone_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_json(v) for v in obj]
    return obj


# 正在记录命中的缓存键（见 ResponseCache.recording）。放在上下文里：巩固在线程池里抽取时复制
# 调用方的上下文，那些线程里的命中也记得到
_HITS: ContextVar[set[str] | None] = ContextVar("cuemem_llm_cache_hits", default=None)


def request_key(request: dict[str, Any]) -> str:
    """请求的规范化哈希：字段顺序不同但内容相同的请求得到同一个键。"""
    canonical = json.dumps(
        request, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class _HoldLock:
    """一次遗忘（hold 到 settle）的锁：<缓存>.holds/ 下一个只用来上锁的 SQLite 文件，核对完之前
    一直开着它的排他事务。进程退出（包括崩溃）时操作系统释放这把锁：别的进程、同一进程里别的
    缓存对象据此分辨"中途退出了"与"还在核对"（见 ResponseCache._drop_held）。用 SQLite 的锁而不是
    fcntl：Windows 上一样可用，同一进程里的另一个连接也看得到它。内存里的缓存（path 为 None）只有
    一个对象用，不需要文件。"""

    def __init__(self, directory: Path | None) -> None:
        self.token = uuid.uuid4().hex
        self._conn: sqlite3.Connection | None = None
        self._path = directory / self.token if directory is not None else None
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(
                str(self._path), isolation_level=None, check_same_thread=False
            )
            self._conn.execute("BEGIN EXCLUSIVE")

    def release(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if self._path is not None:
            self._path.unlink(missing_ok=True)

    @staticmethod
    def alive(directory: Path | None, token: str) -> bool:
        """这把锁还有人持有：那次遗忘还在核对。"""
        path = directory / token if directory is not None else None
        if path is None or not path.exists():
            return False
        probe = sqlite3.connect(str(path), timeout=0, isolation_level=None)
        try:
            probe.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:  # database is locked
            return True
        finally:
            probe.close()
        return False


class ResponseCache:
    def __init__(self, path: Path | None, *, best_effort: bool = False) -> None:
        """best_effort：磁盘满了、只读时 put 记一条警告、不抛出（见 store.files.spare_write），
        这次的回复照样返回，只是没有缓存。只有 MemorySystem.from_settings（SDK、服务与命令行）
        打开；评测与脚本用默认的 False，写不进缓存时照样出错（缓存是复现结果的依据）。"""
        self._path = path
        self.best_effort = best_effort
        self.failing = False  # 上一次 put 因为磁盘写不进去（接连失败只记一次警告）
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        # 几个评测进程共用一份缓存：写锁多等一会儿（默认 5 秒），免得忙时报 "database is locked"
        self._conn = sqlite3.connect(
            str(path) if path else ":memory:", check_same_thread=False, timeout=60.0
        )
        self._lock = threading.Lock()
        self._locks_dir = path.with_name(path.name + ".holds") if path is not None else None
        self._holds: dict[str, _HoldLock] = {}  # 本对象标记着、还没核对的归属
        self._deletes = 0
        self._mem: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._mem_version: tuple[int, int] | None = None
        with self._lock:
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA secure_delete=ON")  # 遗忘时删除的条目不留在空闲页里
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS llm_cache ("
                    " key TEXT PRIMARY KEY, model TEXT NOT NULL, response TEXT NOT NULL,"
                    " created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, scope TEXT)"
                )
                columns = {row[1] for row in self._conn.execute("PRAGMA table_info(llm_cache)")}
                if "scope" not in columns:  # N3 之前建的缓存库
                    self._conn.execute("ALTER TABLE llm_cache ADD COLUMN scope TEXT")
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_llm_cache_scope ON llm_cache (scope)"
                )
                # 遗忘时标记、待核对的条目（见 hold、settle）；owner 是标记它的那次遗忘的锁
                # （_HoldLock）
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS llm_cache_held ("
                    " key TEXT PRIMARY KEY, scope TEXT NOT NULL, owner TEXT)"
                )
                held = {row[1] for row in self._conn.execute("PRAGMA table_info(llm_cache_held)")}
                if "owner" not in held:  # 第二轮复审之前建的缓存库：那时的标记没有 owner
                    self._conn.execute("ALTER TABLE llm_cache_held ADD COLUMN owner TEXT")
                self._conn.commit()
            except BaseException:  # 打开时出错（文件损坏、不是 SQLite 数据库）：不留句柄
                self._conn.close()
                raise
        self._drop_held()

    def _sync_mem_locked(self) -> None:
        """检查外部进程是否修改/删除了 SQLite 响应缓存；若版本变化则清空内存 L1 缓存。"""
        if self._path is None:
            return
        changed = int(self._conn.execute("PRAGMA data_version").fetchone()[0])
        ver = (self._deletes, changed)
        if self._mem_version != ver:
            self._mem.clear()
            self._mem_version = ver

    def _mem_put_locked(self, key: str, value: dict[str, Any]) -> None:
        self._mem[key] = value
        self._mem.move_to_end(key)
        while len(self._mem) > _MEM_CACHE_MAX:
            self._mem.popitem(last=False)

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            self._sync_mem_locked()
            cached = self._mem.get(key)
            if cached is not None:
                self._mem.move_to_end(key)
                hits = _HITS.get()
                if hits is not None:
                    hits.add(key)
                return _clone_json(cached)
            row = self._conn.execute(
                "SELECT response FROM llm_cache WHERE key = ?", (key,)
            ).fetchone()
            hits = _HITS.get()
            if row is not None and hits is not None:
                hits.add(key)
            if row is None:
                return None
            parsed: dict[str, Any] = json.loads(row[0])
            self._mem_put_locked(key, _clone_json(parsed))
            return parsed

    @contextmanager
    def recording(self, hits: set[str] | None = None) -> Iterator[set[str]]:
        """把 with 块里命中过的缓存键记进 hits（包括复制了这个上下文的线程里的命中）。遗忘重放时
        用，见 settle。"""
        hits = set() if hits is None else hits
        token = _HITS.set(hits)
        try:
            yield hits
        finally:
            _HITS.reset(token)

    def hold(self, scope: str) -> int:
        """遗忘开始时标记这个归属下的全部条目，等重放之后核对（settle）：重放时原样用到的留下，
        其余删掉。标记写在库里，带上这次遗忘的锁（_HoldLock）：进程在核对之前退出时锁随之释放，
        下次打开缓存就把它们全部删掉。返回条数。"""
        with self._lock:
            lock = self._holds.get(scope)
            if lock is None:
                lock = self._holds[scope] = _HoldLock(self._locks_dir)
            cursor = self._conn.execute(
                "INSERT OR IGNORE INTO llm_cache_held (key, scope, owner)"
                " SELECT key, scope, ? FROM llm_cache WHERE scope = ?",
                (lock.token, scope),
            )
            self._conn.commit()
            return max(cursor.rowcount, 0)

    def settle(self, scope: str, kept: Collection[str]) -> int:
        """核对本对象 hold 标记的条目：键在 kept 里的（重放时命中过，见 recording）留下，其余
        删掉，删除时覆写、删了就截断 WAL。返回删掉的条数。"""
        with self._lock:
            lock = self._holds.pop(scope, None)
            if lock is None:
                return 0
            held = self._conn.execute(
                "SELECT key FROM llm_cache_held WHERE owner = ?", (lock.token,)
            ).fetchall()
            doomed = [key for (key,) in held if key not in kept]
            deleted = 0
            for start in range(0, len(doomed), 500):
                chunk = doomed[start : start + 500]
                cursor = self._conn.execute(
                    f"DELETE FROM llm_cache WHERE key IN ({', '.join('?' * len(chunk))})", chunk
                )
                deleted += max(cursor.rowcount, 0)
            self._conn.execute("DELETE FROM llm_cache_held WHERE owner = ?", (lock.token,))
            self._conn.commit()  # 删条目与去掉标记一起提交：中途退出时标记还在
            lock.release()  # 提交之后才放锁：放了锁，库里就没有它的标记了
            if deleted:
                self._deletes += 1
                self._mem.clear()
                self._checkpoint()
            return deleted

    def release(self, scope: str) -> None:
        """去掉本对象 hold 的标记，条目全部留下（遗忘在删日志之前出错：日志与派生层都没动，这些
        条目照常可用；原样重试时重新标记、核对）。"""
        with self._lock:
            lock = self._holds.pop(scope, None)
            if lock is None:
                return
            self._conn.execute("DELETE FROM llm_cache_held WHERE owner = ?", (lock.token,))
            self._conn.commit()
            lock.release()

    def _drop_held(self) -> None:
        """删掉还标记着、标记它的那次遗忘已经不在了的条目：上次遗忘重放到一半时进程退出了，没来得及
        核对。别的进程（评测、CLI、另一个服务）或同一进程里别的缓存对象正在核对的不动：以前打开
        缓存就删掉全部标记，正在进行的遗忘随后要原样用到的条目没了，又得付费请求一遍。"""
        with self._lock:
            owners = [o for (o,) in self._conn.execute("SELECT DISTINCT owner FROM llm_cache_held")]
            gone = [o for o in owners if o is None or not _HoldLock.alive(self._locks_dir, o)]
            if not gone:
                return
            dropped = 0
            for owner in gone:
                cursor = self._conn.execute(
                    "DELETE FROM llm_cache WHERE key IN"
                    " (SELECT key FROM llm_cache_held WHERE owner IS ?)",
                    (owner,),
                )
                dropped += max(cursor.rowcount, 0)
                self._conn.execute("DELETE FROM llm_cache_held WHERE owner IS ?", (owner,))
            self._conn.commit()
            self._deletes += 1
            self._mem.clear()
            self._checkpoint()
        if self._locks_dir is not None:
            for owner in gone:  # 崩溃留下的锁文件
                if owner is not None:
                    (self._locks_dir / owner).unlink(missing_ok=True)
        logger.warning("LLM 缓存里有上次遗忘没核对完的 %d 个条目（进程中途退出），已删除", dropped)

    def put(
        self, key: str, model: str, response: dict[str, Any], *, scope: str | None = None
    ) -> None:
        """scope 标记这条缓存属于哪个记忆空间，遗忘时据此清理（见 delete_scope、hold）。"""
        payload = json.dumps(response, ensure_ascii=False)
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT OR REPLACE INTO llm_cache (key, model, response, scope)"
                    " VALUES (?, ?, ?, ?)",
                    (key, model, payload, scope),
                )
                self._conn.commit()
            except sqlite3.OperationalError as exc:
                spare_write(
                    self._conn,
                    exc,
                    best_effort=self.best_effort,
                    failing=self.failing,
                    what="LLM 缓存",
                    path=self._path,
                )
                self.failing = True
            else:
                self.failing = False
                self._sync_mem_locked()
                self._mem_put_locked(key, _clone_json(response))

    def delete_scope(self, scope: str) -> int:
        """删除某个记忆空间产生的全部缓存条目：回复里可能含有被遗忘的个人信息。

        删除时覆写（secure_delete），删了东西就把 WAL 写回并截断：否则被删的回复留在 WAL
        里，直到进程退出。"""
        with self._lock:
            cursor = self._conn.execute("DELETE FROM llm_cache WHERE scope = ?", (scope,))
            self._conn.commit()
            deleted = max(cursor.rowcount, 0)
            if deleted:
                self._deletes += 1
                self._mem.clear()
                self._checkpoint()
            return deleted

    def responses(self, scope: str | None = None) -> list[str]:
        """返回缓存中的原始回复文本（测试与遗忘检查用）。"""
        sql = "SELECT response FROM llm_cache"
        args: tuple[Any, ...] = ()
        if scope is not None:
            sql += " WHERE scope = ?"
            args = (scope,)
        with self._lock:
            return [r[0] for r in self._conn.execute(sql, args).fetchall()]

    def __len__(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0])

    def close(self) -> None:
        """关闭。还没核对的标记留在库里、放掉它们的锁：下次打开缓存时删掉这些条目。"""
        with self._lock:
            for lock in self._holds.values():
                lock.release()
            self._holds.clear()
            self._mem.clear()
            self._conn.close()

    def _checkpoint(self) -> None:
        """把 WAL 写回数据库并截断（调用方持有 self._lock）。别的进程（评测）正在读写这份缓存时
        可能做不完，被删的条目暂时还在 WAL 里：记一条警告。"""
        busy = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
        if busy:
            logger.warning("LLM 缓存的 WAL 没能截断（别的进程正在使用），被删的条目暂时还在 WAL 里")
