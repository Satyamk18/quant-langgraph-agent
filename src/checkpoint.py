"""
Persistent Checkpoint Saver for AlphaAgent LangGraph workflows.
Provides a thread-safe, WAL-enabled SQLite implementation of LangGraph's
BaseCheckpointSaver so graph state persists across supersteps, process
restarts, and multi-turn resumes without requiring external database servers.
"""

from __future__ import annotations

import asyncio
import os
import random
import sqlite3
import threading
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    PendingWrite,
    SerializerProtocol,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.memory import InMemorySaver

DEFAULT_CHECKPOINT_DB = os.path.join("data", "checkpoints.sqlite")


class SqliteCheckpointSaver(BaseCheckpointSaver[str]):
    """
    Thread-safe, persistent SQLite checkpointer for LangGraph.
    Stores checkpoints, channel blobs, and pending task writes using
    LangGraph's native typed serializer (`JsonPlusSerializer`).
    """

    def __init__(
        self,
        db_path: str = DEFAULT_CHECKPOINT_DB,
        *,
        serde: Optional[SerializerProtocol] = None,
    ) -> None:
        super().__init__(serde=serde)
        self.db_path = db_path
        if db_path != ":memory:":
            parent_dir = os.path.dirname(os.path.abspath(db_path))
            os.makedirs(parent_dir, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            db_path,
            check_same_thread=False,
            timeout=30.0,
        )
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if self.db_path != ":memory:":
                cur.execute("PRAGMA journal_mode=WAL;")
                cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA busy_timeout=5000;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    checkpoint_type TEXT NOT NULL,
                    checkpoint_blob BLOB NOT NULL,
                    metadata_type TEXT NOT NULL,
                    metadata_blob BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_checkpoints_lookup
                ON checkpoints (thread_id, checkpoint_ns, checkpoint_id DESC);
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoint_blobs (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    channel TEXT NOT NULL,
                    version TEXT NOT NULL,
                    type TEXT NOT NULL,
                    blob BLOB,
                    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoint_writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    type TEXT NOT NULL,
                    blob BLOB NOT NULL,
                    task_path TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_conn", None) is not None:
                self._conn.close()
                self._conn = None  # type: ignore[assignment]

    def __enter__(self) -> "SqliteCheckpointSaver":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def _load_blobs(
        self,
        thread_id: str,
        checkpoint_ns: str,
        versions: ChannelVersions,
    ) -> Dict[str, Any]:
        if not versions:
            return {}
        result: Dict[str, Any] = {}
        with self._lock:
            cur = self._conn.cursor()
            for channel, ver in versions.items():
                cur.execute(
                    """
                    SELECT type, blob FROM checkpoint_blobs
                    WHERE thread_id = ? AND checkpoint_ns = ? AND channel = ? AND version = ?
                    """,
                    (thread_id, checkpoint_ns, channel, str(ver)),
                )
                row = cur.fetchone()
                if row is None or row[0] == "empty":
                    continue
                result[channel] = self.serde.loads_typed((row[0], bytes(row[1])))
        return result

    def _load_writes(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> List[PendingWrite]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT task_id, channel, type, blob
                FROM checkpoint_writes
                WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                ORDER BY idx ASC
                """,
                (thread_id, checkpoint_ns, checkpoint_id),
            )
            rows = cur.fetchall()
        return [
            (task_id, channel, self.serde.loads_typed((val_type, bytes(blob))))
            for task_id, channel, val_type, blob in rows
        ]

    def _row_to_tuple(
        self,
        thread_id: str,
        checkpoint_ns: str,
        row: Tuple[Any, ...],
        explicit_config: Optional[RunnableConfig] = None,
    ) -> CheckpointTuple:
        (
            checkpoint_id,
            parent_checkpoint_id,
            cp_type,
            cp_blob,
            meta_type,
            meta_blob,
        ) = row

        checkpoint_: Checkpoint = self.serde.loads_typed((cp_type, bytes(cp_blob)))
        metadata: CheckpointMetadata = self.serde.loads_typed(
            (meta_type, bytes(meta_blob))
        )
        channel_values = self._load_blobs(
            thread_id, checkpoint_ns, checkpoint_.get("channel_versions", {})
        )
        pending_writes = self._load_writes(thread_id, checkpoint_ns, checkpoint_id)

        tuple_config: RunnableConfig = explicit_config or {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }
        parent_config: Optional[RunnableConfig] = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": parent_checkpoint_id,
                }
            }
            if parent_checkpoint_id
            else None
        )

        return CheckpointTuple(
            config=tuple_config,
            checkpoint={
                **checkpoint_,
                "channel_values": channel_values,
            },
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        with self._lock:
            cur = self._conn.cursor()
            if checkpoint_id:
                cur.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id,
                           checkpoint_type, checkpoint_blob,
                           metadata_type, metadata_blob
                    FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id),
                )
            else:
                cur.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id,
                           checkpoint_type, checkpoint_blob,
                           metadata_type, metadata_blob
                    FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ?
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                )
            row = cur.fetchone()

        if row is None:
            return None

        return self._row_to_tuple(
            thread_id,
            checkpoint_ns,
            row,
            explicit_config=config if checkpoint_id else None,
        )

    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[Dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        query = """
            SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                   checkpoint_type, checkpoint_blob, metadata_type, metadata_blob
            FROM checkpoints
        """
        clauses: List[str] = []
        params: List[Any] = []

        if config:
            clauses.append("thread_id = ?")
            params.append(config["configurable"]["thread_id"])
            if "checkpoint_ns" in config["configurable"] and config["configurable"]["checkpoint_ns"] is not None:
                clauses.append("checkpoint_ns = ?")
                params.append(config["configurable"]["checkpoint_ns"])
            if cp_id := get_checkpoint_id(config):
                clauses.append("checkpoint_id = ?")
                params.append(cp_id)

        if before and (before_id := get_checkpoint_id(before)):
            clauses.append("checkpoint_id < ?")
            params.append(before_id)

        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY checkpoint_id DESC"

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(query, params)
            rows = cur.fetchall()

        remaining = limit
        for row in rows:
            thread_id = row[0]
            checkpoint_ns = row[1]
            meta_type, meta_blob = row[6], row[7]
            metadata: CheckpointMetadata = self.serde.loads_typed(
                (meta_type, bytes(meta_blob))
            )
            if filter and not all(
                query_value == metadata.get(query_key)
                for query_key, query_value in filter.items()
            ):
                continue

            if remaining is not None:
                if remaining <= 0:
                    break
                remaining -= 1

            yield self._row_to_tuple(thread_id, checkpoint_ns, row[2:])

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        c = checkpoint.copy()
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        parent_checkpoint_id = config["configurable"].get("checkpoint_id")
        values: Dict[str, Any] = c.pop("channel_values")  # type: ignore[misc]

        cp_type, cp_blob = self.serde.dumps_typed(c)
        meta_type, meta_blob = self.serde.dumps_typed(
            get_checkpoint_metadata(config, metadata)
        )

        blob_rows: List[Tuple[str, str, str, str, str, Optional[bytes]]] = []
        for k, v in new_versions.items():
            if k in values:
                val_type, val_blob = self.serde.dumps_typed(values[k])
                blob_rows.append((thread_id, checkpoint_ns, k, str(v), val_type, val_blob))
            else:
                blob_rows.append((thread_id, checkpoint_ns, k, str(v), "empty", b""))

        with self._lock:
            cur = self._conn.cursor()
            if blob_rows:
                cur.executemany(
                    """
                    INSERT OR REPLACE INTO checkpoint_blobs
                    (thread_id, checkpoint_ns, channel, version, type, blob)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    blob_rows,
                )
            cur.execute(
                """
                INSERT OR REPLACE INTO checkpoints
                (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                 checkpoint_type, checkpoint_blob, metadata_type, metadata_blob)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint["id"],
                    parent_checkpoint_id,
                    cp_type,
                    cp_blob,
                    meta_type,
                    meta_blob,
                ),
            )
            self._conn.commit()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]

        with self._lock:
            cur = self._conn.cursor()
            for idx, (channel, value) in enumerate(writes):
                mapped_idx = WRITES_IDX_MAP.get(channel, idx)
                val_type, val_blob = self.serde.dumps_typed(value)
                sql = (
                    """
                    INSERT OR IGNORE INTO checkpoint_writes
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, blob, task_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """
                    if mapped_idx >= 0
                    else """
                    INSERT OR REPLACE INTO checkpoint_writes
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, blob, task_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """
                )
                cur.execute(
                    sql,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        task_id,
                        mapped_idx,
                        channel,
                        val_type,
                        val_blob,
                        task_path,
                    ),
                )
            self._conn.commit()

    def delete_thread(self, thread_id: str) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
            cur.execute("DELETE FROM checkpoint_blobs WHERE thread_id = ?", (thread_id,))
            cur.execute("DELETE FROM checkpoint_writes WHERE thread_id = ?", (thread_id,))
            self._conn.commit()

    def list_threads(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Returns recent persisted thread IDs and their latest checkpoint metadata."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT thread_id, MAX(checkpoint_id) as latest_cp, COUNT(*) as steps
                FROM checkpoints
                GROUP BY thread_id
                ORDER BY latest_cp DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cur.fetchall()

        summaries: List[Dict[str, Any]] = []
        for thread_id, latest_cp, steps in rows:
            tup = self.get_tuple(
                {"configurable": {"thread_id": thread_id, "checkpoint_id": latest_cp}}
            )
            channel_values = tup.checkpoint.get("channel_values", {}) if tup else {}
            summaries.append(
                {
                    "thread_id": thread_id,
                    "latest_checkpoint_id": latest_cp,
                    "supersteps": steps,
                    "intent": channel_values.get("intent"),
                    "ticker": channel_values.get("ticker"),
                    "query": channel_values.get("query"),
                }
            )
        return summaries

    async def aget_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[Dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(
            self.put, config, checkpoint, metadata, new_versions
        )

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)

    def get_next_version(self, current: Optional[str], channel: None) -> str:
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"


_CHECKPOINTER_CACHE: Dict[Tuple[str, str], BaseCheckpointSaver[Any]] = {}
_CACHE_LOCK = threading.Lock()


def get_checkpointer(
    db_path: Optional[str] = None,
    backend: Optional[str] = None,
) -> BaseCheckpointSaver[Any]:
    """
    Returns the configured LangGraph checkpointer singleton.
    - ALPHA_CHECKPOINT_BACKEND=sqlite (default): persistent WAL SQLite checkpointer
    - ALPHA_CHECKPOINT_BACKEND=memory: volatile InMemorySaver
    """
    resolved_backend = (
        backend or os.getenv("ALPHA_CHECKPOINT_BACKEND", "sqlite")
    ).strip().lower()
    resolved_db = db_path or os.getenv("ALPHA_CHECKPOINT_DB", DEFAULT_CHECKPOINT_DB)
    cache_key = (resolved_backend, resolved_db)

    with _CACHE_LOCK:
        if cache_key in _CHECKPOINTER_CACHE:
            return _CHECKPOINTER_CACHE[cache_key]

        if resolved_backend == "memory":
            saver: BaseCheckpointSaver[Any] = InMemorySaver()
        else:
            saver = SqliteCheckpointSaver(db_path=resolved_db)

        _CHECKPOINTER_CACHE[cache_key] = saver
        return saver
