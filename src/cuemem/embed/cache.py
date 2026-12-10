"""向量缓存：按"模型 + 维度 + 类型 + 指令 + 文本"的哈希缓存结果，同一段文本只向量化一次。

评测时大量会话在不同样本间重复出现，这层缓存能省下大部分向量化费用。
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from cuemem.core.ids import content_hash
from cuemem.embed.base import EmbeddingBatch, EmbedKind, FloatArray, SparseVector, TextEmbedder
from cuemem.store.files import spare_write

CachedVector = tuple[FloatArray, SparseVector | None]
_MEM_CACHE_MAX = 4096  # 单进程内存 L1 向量缓存上限（约 16 MB @ 1024d float32）

logger = logging.getLogger(__name__)


class EmbeddingCache:
    def __init__(self, path: Path | None, *, best_effort: bool = False) -> None:
        """best_effort：磁盘满了、只读时 put_many 记一条警告、不抛出（见 store.files.spare_write），
        这次的向量照样返回，只是没有缓存。只有 MemorySystem.from_settings 打开（经 build_embedder
        的 cache_best_effort）；评测与脚本用默认的 False。"""
        self._path = path
        self.best_effort = best_effort
        self.failing = False  # 上一次 put_many 因为磁盘写不进去（接连失败只记一次警告）
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        # 几个评测进程共用一份缓存：写锁多等一会儿（默认 5 秒），免得忙时报 "database is locked"
        self._conn = sqlite3.connect(
            str(path) if path else ":memory:", check_same_thread=False, timeout=60.0
        )
        self._lock = threading.Lock()
        self._deletes = 0  # 删过几次条目（见 version）
        self._mem: OrderedDict[str, CachedVector] = OrderedDict()
        self._mem_version: tuple[int, int] | None = None
        with self._lock:
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA secure_delete=ON")  # 遗忘时删除的条目不留在空闲页里
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS embed_cache ("
                    " key TEXT PRIMARY KEY, dense BLOB NOT NULL, sparse_idx BLOB, sparse_val BLOB)"
                )
                self._conn.commit()
            except BaseException:  # 打开时出错（文件损坏、不是 SQLite 数据库）：不留句柄
                self._conn.close()
                raise

    def _sync_mem_locked(self) -> None:
        """检查外部进程是否修改/删除了 SQLite 向量缓存；若版本变化则清空内存 L1 缓存。"""
        if self._path is None:
            return
        changed = int(self._conn.execute("PRAGMA data_version").fetchone()[0])
        ver = (self._deletes, changed)
        if self._mem_version != ver:
            self._mem.clear()
            self._mem_version = ver

    def _mem_put_locked(self, key: str, dense: FloatArray, sparse: SparseVector | None) -> None:
        self._mem[key] = (dense, sparse)
        self._mem.move_to_end(key)
        while len(self._mem) > _MEM_CACHE_MAX:
            self._mem.popitem(last=False)

    def get_many(self, keys: Sequence[str]) -> dict[str, CachedVector]:
        found: dict[str, CachedVector] = {}
        unique = list(dict.fromkeys(keys))
        if not unique:
            return found
        with self._lock:
            self._sync_mem_locked()
            missing: list[str] = []
            for key in unique:
                cached = self._mem.get(key)
                if cached is not None:
                    self._mem.move_to_end(key)
                    found[key] = (cached[0].copy(), cached[1])
                else:
                    missing.append(key)
            for start in range(0, len(missing), 500):
                chunk = missing[start : start + 500]
                placeholders = ", ".join("?" for _ in chunk)
                rows = self._conn.execute(
                    "SELECT key, dense, sparse_idx, sparse_val FROM embed_cache"
                    f" WHERE key IN ({placeholders})",
                    chunk,
                ).fetchall()
                for key, dense, sparse_idx, sparse_val in rows:
                    sparse = None
                    if sparse_idx is not None:
                        sparse = SparseVector(
                            indices=np.frombuffer(sparse_idx, dtype=np.uint32).tolist(),
                            values=np.frombuffer(sparse_val, dtype=np.float32).tolist(),
                        )
                    vec = np.frombuffer(dense, dtype=np.float32).copy()
                    self._mem_put_locked(key, vec, sparse)
                    found[key] = (vec.copy(), sparse)
        return found

    def put_many(self, items: Sequence[tuple[str, FloatArray, SparseVector | None]]) -> None:
        rows = [
            (
                key,
                np.asarray(dense, dtype=np.float32).tobytes(),
                None if sparse is None else np.asarray(sparse.indices, dtype=np.uint32).tobytes(),
                None if sparse is None else np.asarray(sparse.values, dtype=np.float32).tobytes(),
            )
            for key, dense, sparse in items
        ]
        with self._lock:
            try:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO embed_cache (key, dense, sparse_idx, sparse_val)"
                    " VALUES (?, ?, ?, ?)",
                    rows,
                )
                self._conn.commit()
            except sqlite3.OperationalError as exc:
                spare_write(
                    self._conn,
                    exc,
                    best_effort=self.best_effort,
                    failing=self.failing,
                    what="向量缓存",
                    path=self._path,
                )
                self.failing = True
            else:
                self.failing = False
                self._sync_mem_locked()
                for key, dense, sparse in items:
                    self._mem_put_locked(key, np.array(dense, dtype=np.float32, copy=True), sparse)

    def delete_many(self, keys: Sequence[str]) -> int:
        """删除若干条缓存（遗忘时清理被删内容的向量：向量本身也可能泄露原文信息）。

        删除时覆写（secure_delete），删了东西就把 WAL 写回并截断：否则被删的键与向量留在
        WAL 里，直到进程退出。截断的是整个文件的 WAL，同一个文件的别的连接（评测与 tune_mm 里
        图片向量器另开的；MemorySystem.from_settings 让图片与文本共用这一个）不用再截断一次。"""
        deleted = 0
        unique = list(dict.fromkeys(keys))
        with self._lock:
            for key in unique:
                self._mem.pop(key, None)
            for start in range(0, len(unique), 500):
                chunk = unique[start : start + 500]
                marks = ", ".join("?" for _ in chunk)
                cursor = self._conn.execute(
                    f"DELETE FROM embed_cache WHERE key IN ({marks})", chunk
                )
                deleted += max(cursor.rowcount, 0)
            self._conn.commit()
            if deleted:
                self._deletes += 1
                self._mem.clear()
                self._mem_version = None
                self._checkpoint()
        return deleted

    def version(self) -> tuple[int, int]:
        """缓存的版本：两次读到的相同，期间就没有删过条目（本连接删的，或别的连接写过、
        删过），之前读到的向量与现在再查一遍逐位相同（巩固据此跨运行复用向量）。"""
        with self._lock:
            changed = int(self._conn.execute("PRAGMA data_version").fetchone()[0])
            return self._deletes, changed

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _checkpoint(self) -> None:
        """把 WAL 写回数据库并截断（调用方持有 self._lock）。别的进程（评测）正在读写这份缓存时
        可能做不完，被删的条目暂时还在 WAL 里：记一条警告。"""
        busy = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
        if busy:
            logger.warning("向量缓存的 WAL 没能截断（别的进程正在使用），被删的条目暂时还在 WAL 里")


class CachedEmbedder:
    """包装任意 TextEmbedder：先查缓存，只把未命中的文本交给内部模型。"""

    def __init__(
        self,
        inner: TextEmbedder,
        cache: EmbeddingCache,
        *,
        instruct: str | None = None,
        chunk_size: int = 50,
    ) -> None:
        self.inner = inner
        self.cache = cache
        self.instruct = instruct
        self.chunk_size = chunk_size

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def dim(self) -> int:
        return self.inner.dim

    @property
    def supports_sparse(self) -> bool:
        return self.inner.supports_sparse

    def embed(self, texts: Sequence[str], kind: EmbedKind) -> EmbeddingBatch:
        keys = [self._key(text, kind) for text in texts]
        found = self.cache.get_many(keys)
        missing: dict[str, str] = {}  # 键 → 文本，同一批里的重复文本只算一次
        for key, text in zip(keys, texts, strict=True):
            if key not in found:
                missing.setdefault(key, text)
        tokens = 0
        pending = list(missing.items())
        # 分块向量化，每块完成就写入缓存：中途失败时，已经付费的结果不会丢
        for start in range(0, len(pending), self.chunk_size):
            chunk = pending[start : start + self.chunk_size]
            batch = self.inner.embed([text for _, text in chunk], kind)
            new_items: list[tuple[str, FloatArray, SparseVector | None]] = []
            for row, (key, _) in enumerate(chunk):
                sparse = batch.sparse[row] if batch.sparse is not None else None
                found[key] = (batch.dense[row], sparse)
                new_items.append((key, batch.dense[row], sparse))
            self.cache.put_many(new_items)
            tokens += batch.tokens
        if not keys:
            return EmbeddingBatch(dense=np.zeros((0, self.dim), dtype=np.float32), tokens=0)
        dense = np.vstack([found[key][0] for key in keys]).astype(np.float32)
        sparse_out = (
            [found[key][1] or SparseVector(indices=[], values=[]) for key in keys]
            if self.supports_sparse
            else None
        )
        return EmbeddingBatch(dense=dense, sparse=sparse_out, tokens=tokens)

    def version(self) -> tuple[int, int]:
        """见 EmbeddingCache.version：版本没变时，同一段文本再向量化一次得到逐位相同的结果、
        也不会发出请求（之前得到过的向量都在缓存里）。"""
        return self.cache.version()

    def cached(self, texts: Sequence[str], kind: EmbedKind) -> set[str]:
        """返回 texts 中已经在缓存里的那些（测试与遗忘检查用）。"""
        keys = {self._key(text, kind): text for text in texts}
        return {keys[k] for k in self.cache.get_many(list(keys))}

    def purge(self, texts: Sequence[str], kind: EmbedKind = "document") -> int:
        """从缓存中删除这些文本的向量。"""
        return self.cache.delete_many([self._key(text, kind) for text in texts])

    def _key(self, text: str, kind: EmbedKind) -> str:
        instruct = (self.instruct or "") if kind == "query" else ""
        parts = [self.inner.name, str(self.inner.dim), str(self.inner.supports_sparse), kind]
        return content_hash("\x1f".join([*parts, instruct, text]))
