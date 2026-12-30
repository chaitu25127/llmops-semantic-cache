"""Analytics persistence with graceful degradation.

* PostgreSQL reachable  -> every record is stored in ``request_logs`` and
  metrics are aggregated with SQL-backed reads (authoritative across workers).
* PostgreSQL disabled or unreachable -> an in-memory ring buffer keeps the most
  recent records so /v1/metrics and the benchmark still work. The cache itself
  never depends on PostgreSQL.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import asdict, fields
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from .metrics import summarize
from .models import Base, RequestLog
from .records import RequestRecord

logger = logging.getLogger(__name__)

_RECORD_FIELDS = tuple(f.name for f in fields(RequestRecord))


class AnalyticsStore:
    def __init__(
        self,
        postgres_dsn: str | None,
        *,
        enabled: bool = True,
        max_memory_records: int = 10_000,
    ) -> None:
        self._dsn = postgres_dsn
        self._enabled = enabled
        self._engine: AsyncEngine | None = None
        self._sessionmaker: async_sessionmaker[AsyncSession] | None = None
        self._memory: deque[RequestRecord] = deque(maxlen=max_memory_records)
        self._available = False
        self._init_error: str | None = None
        self._init_lock = asyncio.Lock()

    # ── lifecycle ────────────────────────────────────────────────────────
    @property
    def available(self) -> bool:
        return self._available

    @property
    def backend(self) -> str:
        return "postgres" if self._available else "memory"

    @property
    def init_error(self) -> str | None:
        return self._init_error

    async def init(self, *, attempts: int = 2, retry_delay: float = 0.5) -> None:
        if not self._enabled or not self._dsn:
            logger.info("PostgreSQL analytics disabled (ANALYTICS_ENABLED=false); using in-memory metrics only")
            return
        async with self._init_lock:
            if self._available:
                return
            last_exc: Exception | None = None
            for attempt in range(1, attempts + 1):
                engine: AsyncEngine | None = None
                try:
                    engine = create_async_engine(
                        self._dsn,
                        pool_pre_ping=True,
                        connect_args={"timeout": 5},
                    )
                    async with engine.begin() as conn:
                        await conn.run_sync(Base.metadata.create_all)
                except Exception as exc:  # noqa: BLE001 - any failure means "degrade to memory mode"
                    last_exc = exc
                    if engine is not None:
                        await engine.dispose()
                    logger.warning(
                        "PostgreSQL connection attempt %d/%d failed: %s: %s",
                        attempt,
                        attempts,
                        type(exc).__name__,
                        exc,
                    )
                    if attempt < attempts:
                        await asyncio.sleep(retry_delay)
                    continue
                self._engine = engine
                self._sessionmaker = async_sessionmaker(engine, expire_on_commit=False)
                self._available = True
                self._init_error = None
                logger.info("PostgreSQL analytics ready")
                return

            self._available = False
            self._init_error = f"{type(last_exc).__name__}: {last_exc}" if last_exc else "unknown error"
            logger.warning(
                "PostgreSQL unavailable (%s); falling back to an in-memory analytics buffer",
                self._init_error,
            )

    async def close(self) -> None:
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            self._sessionmaker = None
            self._available = False

    # ── writes ───────────────────────────────────────────────────────────
    async def record(self, record: RequestRecord) -> None:
        self._memory.append(record)
        if not self._available or self._sessionmaker is None:
            return
        try:
            async with self._sessionmaker() as session:
                session.add(RequestLog(**asdict(record)))
                await session.commit()
        except Exception as exc:  # noqa: BLE001 - analytics must never break a chat request
            logger.warning("Failed to persist request log to PostgreSQL: %s: %s", type(exc).__name__, exc)

    async def reset(self) -> None:
        self._memory.clear()
        if not self._available or self._sessionmaker is None:
            return
        try:
            async with self._sessionmaker() as session:
                await session.execute(delete(RequestLog))
                await session.commit()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to reset PostgreSQL request logs: %s: %s", type(exc).__name__, exc)

    # ── reads ────────────────────────────────────────────────────────────
    @staticmethod
    def _row_to_record(row: RequestLog) -> RequestRecord:
        return RequestRecord(**{name: getattr(row, name) for name in _RECORD_FIELDS})

    async def _load_records(self, namespace: str | None = None) -> list[RequestRecord]:
        if self._available and self._sessionmaker is not None:
            try:
                stmt = select(RequestLog)
                if namespace is not None:
                    stmt = stmt.where(RequestLog.namespace == namespace)
                stmt = stmt.order_by(RequestLog.id)
                async with self._sessionmaker() as session:
                    rows = (await session.execute(stmt)).scalars().all()
                return [self._row_to_record(row) for row in rows]
            except Exception as exc:  # noqa: BLE001 - fall back to the in-memory buffer
                logger.warning(
                    "Failed to read metrics from PostgreSQL (%s: %s); using in-memory buffer",
                    type(exc).__name__,
                    exc,
                )

        records = list(self._memory)
        if namespace is not None:
            records = [r for r in records if r.namespace == namespace]
        return records

    async def metrics(self, namespace: str | None = None) -> dict[str, Any]:
        return summarize(await self._load_records(namespace))
